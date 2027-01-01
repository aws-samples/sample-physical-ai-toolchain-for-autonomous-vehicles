"""DataLakeStack: the data lake bucket (the hub of every stage) and the restricted bucket (everything before
anonymisation), whose policy denies the payload reads to all but the roles that need them. The other stacks find both
through the SSM contract, not an export, so a teardown with --keep-data keeps this stack.
"""

from __future__ import annotations

from aws_cdk import CfnOutput, Stack, aws_iam as iam, aws_kms as kms, aws_s3 as s3
from constructs import Construct

from stacks import layout, ssm_contract
from stacks.buckets import (
    PII_TAG,
    access_log_bucket,
    data_bucket,
    data_rule,
    expire,
    metadata_key,
    metadata_tables,
    retain_policies,
    tidy,
    unredacted,
)
from stacks.constants import BUCKET_NAME
from stacks.storage import PAYLOAD_READ_ACTIONS, Byo, fixed_role_arn, fixed_role_name, restricted_statements

# The scope of -c replicateClips=true, the same as pai data sync-clips
REPLICATE_PREFIX = "clips/"
# Write-once: a PutObject must send If-None-Match: * (pai infra deploy probes it)
REGISTER_PREFIX = "catalog/runs/"
# The runner roles of a GPU Region use DataLakeKey by its alias (base_stack.grant_status_records)
DATALAKE_KEY_ALIAS = "alias/pai-auto-datalake"


class DataLakeStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        days: dict,
        anonymise: bool = False,
        recordings: bool = False,
        dataset_import: bool = False,
        raw_readers: list[str] | None = None,
        replica: dict[str, str] | None = None,
        archive: bool = True,
        metadata: bool = True,
        own: Byo | None = None,
        own_restricted: Byo | None = None,
        **kw,
    ) -> None:
        """days: the lifecycle values (rawRetentionDays None keeps the raw data).
        anonymise, recordings, dataset_import: the gates of the PhysicalAiAutoIngest roles that the restricted bucket's
        read deny exempts (storage.READER_GATES); anonymise also denies the reads of the extraction's camera videos.
        raw_readers: more role ARNs that can read the restricted payloads (-c rawReaders).
        own, own_restricted: buckets that the deployment brings (None: this stack makes it). No policy goes on them."""
        super().__init__(scope, cid, **kw)
        raw = days["rawRetentionDays"]
        # PhysicalAiAutoArtifacts of this region uses this key too
        self.metadata_key = (
            metadata_key(self, "pai-auto S3 Metadata tables (PhysicalAiAutoDataLake MetadataKey)") if metadata else None
        )
        if own:
            bucket_name, key_arn = own.bucket, own.key_arn
        else:
            # A GPU region's stack that cannot read this region's contract finds the key by its alias.
            key = kms.Key(
                self,
                "DataLakeKey",
                enable_key_rotation=True,
                alias=DATALAKE_KEY_ALIAS,
                description="pai-auto data lake (PhysicalAiAutoDataLake DataLakeKey)",
            )
            logs = access_log_bucket(self, "AccessLogs", "datalake-access-logs", days["accessLogDays"])
            # The unredacted copies of PII_PREFIXES expire after -c rawRetentionDays (no default: the owner and the
            # legal team set it). The expiry adds a delete marker; the tidy rule deletes the data later.
            self.bucket = data_bucket(
                self,
                "DataLake",
                "datalake",
                key,
                logs,
                bucket_key=True,
                eventbridge=True,
                lifecycle_rules=[
                    tidy(days["datalakeNoncurrentDays"], days["abortMultipartDays"]),
                    # Originals copied in outside `pai data upload` keep their expiry
                    data_rule("raw/", raw),
                    data_rule("extracted/", raw),
                    data_rule("runs/ncore/", raw),
                    *(data_rule(p) for p in layout.PII_PREFIXES["datalake"]),
                    *unredacted(layout.PII_PREFIXES["datalake"], raw),
                    expire("athena-results/", days["athenaResultsDays"]),
                ],
            )
            if anonymise:
                self._deny_legacy_reads(raw_readers or [])
            # An overwrite would change a run's identity and inputs
            self.bucket.add_to_resource_policy(
                iam.PolicyStatement(
                    sid="DenyRegisterOverwrite",
                    effect=iam.Effect.DENY,
                    principals=[iam.AnyPrincipal()],
                    actions=["s3:PutObject"],
                    resources=[self.bucket.arn_for_objects(f"{REGISTER_PREFIX}*")],
                    conditions={"Null": {"s3:if-none-match": "true"}},
                )
            )
            if replica:
                self._replicate_clips(key, replica)
            if self.metadata_key:
                metadata_tables(self.bucket, self.metadata_key.key_arn, days["metadataJournalDays"])
            retain_policies(logs, self.bucket)
            bucket_name, key_arn = self.bucket.bucket_name, key.key_arn

        if own_restricted:
            restricted_name, restricted_key_arn = own_restricted.bucket, own_restricted.key_arn
        else:
            rkey = kms.Key(
                self,
                "RestrictedKey",
                enable_key_rotation=True,
                description="pai-auto restricted bucket (PhysicalAiAutoDataLake RestrictedKey)",
            )
            rlogs = access_log_bucket(self, "RestrictedAccessLogs", "restricted-access-logs", days["accessLogDays"])
            # No Bucket Key: the request rate is low, and each read is a KMS Decrypt with the object ARN as context.
            self.restricted = data_bucket(
                self,
                "Restricted",
                "restricted",
                rkey,
                rlogs,
                bucket_key=False,
                eventbridge=True,
                lifecycle_rules=[
                    tidy(days["restrictedNoncurrentDays"], days["abortMultipartDays"]),
                    *(data_rule(p, raw) for p in layout.ARCHIVE_PREFIXES),
                    expire("inventory/", days["inventoryDays"]),
                ],
            )
            if archive:
                # One configuration per prefix (a filter takes one prefix). S3 Files cannot read an archived object,
                # so only the restricted payloads archive.
                self.restricted.node.default_child.intelligent_tiering_configurations = [
                    s3.CfnBucket.IntelligentTieringConfigurationProperty(
                        id=f"archive-{p.strip('/')}",
                        status="Enabled",
                        prefix=p,
                        tierings=[
                            s3.CfnBucket.TieringProperty(access_tier="ARCHIVE_ACCESS", days=days["archiveAccessDays"]),
                            s3.CfnBucket.TieringProperty(
                                access_tier="DEEP_ARCHIVE_ACCESS", days=days["deepArchiveAccessDays"]
                            ),
                        ],
                    )
                    for p in layout.ARCHIVE_PREFIXES
                ]
            gates = {"anonymise": anonymise, "recordings": recordings, "datasetImport": dataset_import}
            self._restricted_policy(raw_readers or [], [g for g, on in gates.items() if on])
            # The inventory lists the Intelligent-Tiering tier, which S3 Metadata does not show. The ARN comes from the
            # name: a reference to the bucket in its own inventory or key policy is a dependency cycle.
            restricted_arn = f"arn:{self.partition}:s3:::" + BUCKET_NAME.format(
                purpose="restricted", account=self.account, region=self.region
            )
            self.restricted.add_inventory(
                destination=s3.InventoryDestination(
                    bucket=s3.Bucket.from_bucket_arn(self, "InventoryDestination", restricted_arn),
                    prefix="inventory",
                    bucket_owner=self.account,
                ),
                format=s3.InventoryFormat.PARQUET,
                frequency=s3.InventoryFrequency.WEEKLY,
                include_object_versions=s3.InventoryObjectVersion.CURRENT,
                inventory_id="weekly",
                optional_fields=[
                    "Size",
                    "LastModifiedDate",
                    "StorageClass",
                    "IntelligentTieringAccessTier",
                    "EncryptionStatus",
                ],
            )
            # add_inventory adds this only to a destination bucket of this stack
            self.restricted.add_to_resource_policy(
                iam.PolicyStatement(
                    sid="InventoryDelivery",
                    actions=["s3:PutObject"],
                    principals=[iam.ServicePrincipal("s3.amazonaws.com")],
                    resources=[self.restricted.arn_for_objects("inventory/*")],
                    conditions={
                        "StringEquals": {
                            "aws:SourceAccount": self.account,
                            "s3:x-amz-acl": "bucket-owner-full-control",
                        },
                        "ArnLike": {"aws:SourceArn": restricted_arn},
                    },
                )
            )
            rkey.add_to_resource_policy(
                iam.PolicyStatement(
                    sid="InventoryDelivery",
                    actions=["kms:GenerateDataKey"],
                    resources=["*"],
                    principals=[iam.ServicePrincipal("s3.amazonaws.com")],
                    conditions={
                        "StringEquals": {"aws:SourceAccount": self.account},
                        "ArnLike": {"aws:SourceArn": restricted_arn},
                    },
                )
            )
            if self.metadata_key:
                metadata_tables(self.restricted, self.metadata_key.key_arn, days["metadataJournalDays"])
            retain_policies(rlogs, self.restricted)
            restricted_name, restricted_key_arn = self.restricted.bucket_name, rkey.key_arn

        CfnOutput(self, "DataLakeBucket", value=bucket_name)
        CfnOutput(self, "RestrictedBucket", value=restricted_name)
        ssm_contract.publish_all(
            self,
            "datalake",
            {
                "bucket": bucket_name,
                "key-arn": key_arn,
                "restricted-bucket": restricted_name,
                "restricted-key-arn": restricted_key_arn,
                **({"metadata-key-arn": self.metadata_key.key_arn} if self.metadata_key else {}),
            },
        )

    def _deny_legacy_reads(self, raw_readers: list[str]) -> None:
        """-c anonymise=true: originals and unblurred extractions copied in outside `pai data upload` stay unreadable
        except by the anonymise role and -c rawReaders."""
        who = {"ArnNotEquals": {"aws:PrincipalArn": [fixed_role_arn(self, "ingest", "anonymise"), *raw_readers]}}
        for sid, path in (("DenyRawReads", "raw/*"), ("DenyExtractedVideoReads", "extracted/*/cameras/*.mp4")):
            self.bucket.add_to_resource_policy(
                iam.PolicyStatement(
                    sid=sid,
                    effect=iam.Effect.DENY,
                    principals=[iam.AnyPrincipal()],
                    actions=PAYLOAD_READ_ACTIONS,  # the reads of the restricted bucket's payload deny
                    resources=[self.bucket.arn_for_objects(path)],
                    conditions=who,
                )
            )

    def _restricted_policy(self, raw_readers: list[str], gates: list[str]) -> None:
        """The restricted bucket's denies, which pai preflight also looks for on a brought restricted bucket."""
        b = self.restricted
        for st in restricted_statements(b.bucket_arn, lambda r: fixed_role_arn(self, "ingest", r), gates, raw_readers):
            b.add_to_resource_policy(iam.PolicyStatement.from_json(st))

    # ------------------------------------------------------------------
    # S3 replication of clips/ to the artifacts bucket (-c replicateClips=true): new objects only. The rules filter on
    # pai-pii=redacted and none, so an unredacted or untagged object never replicates. Tag-filtered rules cannot
    # replicate delete markers: an erasure deletes the replica itself. Both buckets have a Bucket Key, so each key's
    # encryption context is its bucket ARN.
    # ------------------------------------------------------------------
    def _replicate_clips(self, src_key: kms.IKey, replica: dict[str, str]) -> None:
        sources = replica["sources"]
        dst_arn = f"arn:{self.partition}:s3:::{replica['bucket']}"
        role = iam.Role(
            self,
            "ClipsReplicationRole",
            role_name=fixed_role_name("datalake", "replication", self.region),
            assumed_by=iam.ServicePrincipal("s3.amazonaws.com"),
            description="S3 replication of the data lake clips/ to the artifacts bucket",
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetReplicationConfiguration", "s3:ListBucket"], resources=[self.bucket.bucket_arn]
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:GetObjectVersionForReplication", "s3:GetObjectVersionAcl", "s3:GetObjectVersionTagging"],
                resources=[self.bucket.arn_for_objects(f"{REPLICATE_PREFIX}*")],
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["s3:ReplicateObject", "s3:ReplicateTags"], resources=[f"{dst_arn}/{REPLICATE_PREFIX}*"]
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Decrypt"],
                resources=[src_key.key_arn],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"s3.{self.region}.amazonaws.com",
                        "kms:EncryptionContext:aws:s3:arn": self.bucket.bucket_arn,
                    }
                },
            )
        )
        role.add_to_policy(
            iam.PolicyStatement(
                actions=["kms:Encrypt", "kms:GenerateDataKey", "kms:Decrypt"],
                resources=[replica["key_arn"]],
                conditions={
                    "StringEquals": {
                        "kms:ViaService": f"s3.{replica['region']}.amazonaws.com",
                        "kms:EncryptionContext:aws:s3:arn": dst_arn,
                    }
                },
            )
        )
        cfn_bucket: s3.CfnBucket = self.bucket.node.default_child
        cfn_bucket.replication_configuration = s3.CfnBucket.ReplicationConfigurationProperty(
            role=role.role_arn,
            rules=[
                s3.CfnBucket.ReplicationRuleProperty(
                    id=f"clips-{src}-{pii}",
                    priority=2 * i + j,
                    status="Enabled",
                    filter=s3.CfnBucket.ReplicationRuleFilterProperty(
                        and_=s3.CfnBucket.ReplicationRuleAndOperatorProperty(
                            prefix=f"{REPLICATE_PREFIX}source={src}/",
                            tag_filters=[s3.CfnBucket.TagFilterProperty(key=PII_TAG, value=pii)],
                        )
                    ),
                    delete_marker_replication=s3.CfnBucket.DeleteMarkerReplicationProperty(status="Disabled"),
                    source_selection_criteria=s3.CfnBucket.SourceSelectionCriteriaProperty(
                        sse_kms_encrypted_objects=s3.CfnBucket.SseKmsEncryptedObjectsProperty(status="Enabled")
                    ),
                    destination=s3.CfnBucket.ReplicationDestinationProperty(
                        bucket=dst_arn,
                        encryption_configuration=s3.CfnBucket.EncryptionConfigurationProperty(
                            replica_kms_key_id=replica["key_arn"]
                        ),
                    ),
                )
                for i, src in enumerate(sources)
                for j, pii in enumerate(("redacted", "none"))
            ],
        )
        # The bucket depends on the role only: its policy refers to the bucket ARN (a cycle), and S3 does not check
        # the role's permissions at PutBucketReplication.
        CfnOutput(self, "ClipsReplicaBucket", value=replica["bucket"])
