"""ArtifactsStack: the artifacts bucket of a GPU Region and its key (stacks/storage.py).
The other stacks find them through the SSM contract, not an export, so a teardown with --keep-data keeps this stack.
A bucket that the deployment brings gets no resource and no policy here: the contract points at it."""

from __future__ import annotations

from aws_cdk import CfnOutput, Stack, aws_kms as kms
from constructs import Construct

from stacks import layout, ssm_contract
from stacks.buckets import (
    access_log_bucket,
    data_bucket,
    data_rule,
    metadata_key,
    metadata_tables,
    noncurrent,
    retain_policies,
    tidy,
    unredacted,
)
from stacks.storage import Byo


class ArtifactsStack(Stack):
    def __init__(
        self,
        scope: Construct,
        cid: str,
        *,
        days: dict,
        own: Byo | None = None,
        metadata: bool = True,
        lake: Stack | None = None,
        **kw,
    ) -> None:
        """days: stacks/layout.py lifecycle_days. own: the bucket that the deployment brings, or None. lake:
        PhysicalAiAutoDataLake when it is in this Region, as its MetadataKey serves this Region too (one per Region)."""
        super().__init__(scope, cid, **kw)
        metadata_key_arn = None
        if metadata and lake is not None:
            self.add_dependency(lake)
            metadata_key_arn = ssm_contract.read(self, "datalake", "metadata-key-arn")
        elif metadata:
            metadata_key_arn = metadata_key(
                self, "pai-auto S3 Metadata tables (PhysicalAiAutoArtifacts MetadataKey)"
            ).key_arn
        if own:
            bucket_name, key_arn = own.bucket, own.key_arn
        else:
            # The description names the key in the KMS console
            key = kms.Key(
                self,
                "ArtifactsKey",
                enable_key_rotation=True,
                description="pai-auto artifacts bucket (PhysicalAiAutoArtifacts ArtifactsKey)",
            )
            logs = access_log_bucket(self, "AccessLogs", "artifacts-access-logs", days["accessLogDays"])
            # Without a Bucket Key every GET is a KMS call, and a large training job would pass the Region's KMS
            # request quota.
            bucket = data_bucket(
                self,
                "Artifacts",
                "artifacts",
                key,
                logs,
                bucket_key=True,
                eventbridge=False,
                # Noncurrent versions and delete markers go, for space and so that nobody uses bad data by mistake. The
                # clip copies expire, as the data lake has the originals. runs/ and models/ are kept. The unredacted
                # copies of PII_PREFIXES get the raw data's maximum age. When rules overlap, S3 applies the shortest.
                lifecycle_rules=[
                    tidy(days["artifactsNoncurrentDays"], days["abortMultipartDays"]),
                    data_rule("clips/", days["artifactsClipsDays"]),
                    noncurrent("cache/", days["artifactsCacheNoncurrentDays"]),
                    noncurrent("checkpoints/", days["artifactsCheckpointNoncurrentDays"]),
                    *(data_rule(p) for p in (*layout.PII_PREFIXES["artifacts"], "models/") if p != "clips/"),
                    *unredacted(layout.PII_PREFIXES["artifacts"], days["rawRetentionDays"]),
                ],
            )
            if metadata_key_arn:
                metadata_tables(bucket, metadata_key_arn, days["metadataJournalDays"])
            retain_policies(logs, bucket)
            bucket_name, key_arn = bucket.bucket_name, key.key_arn

        CfnOutput(self, "ArtifactsBucket", value=bucket_name)
        ssm_contract.publish_all(
            self,
            "artifacts",
            {
                "bucket": bucket_name,
                "key-arn": key_arn,
                **({"metadata-key-arn": metadata_key_arn} if metadata_key_arn else {}),
            },
        )
