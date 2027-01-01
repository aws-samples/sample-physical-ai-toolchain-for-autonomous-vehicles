"""QueryStack: the Glue database pai_auto and the Athena workgroup pai-auto over the data lake's catalogue records.

Partition projection needs no crawler: a dt outside -c catalogStart..NOW or a stage outside layout.STATUS_STAGES
returns no rows and no error. The JSON SerDe reads one record per line, so scripts/run_catalog.py and
scripts/drive_catalog.py write one-line JSON. No role: the operator's credentials run the queries (the restricted
bucket and the private records are not under catalog/; docs/design/s3-layout.md).
"""

from aws_cdk import RemovalPolicy, Stack, aws_athena as athena, aws_glue as glue
from constructs import Construct

from stacks import layout, ssm_contract
from stacks.storage import Store

DATABASE = "pai_auto"
WORKGROUP = "pai-auto"
# The projection's first dt without -c catalogStart
CATALOG_START = "2025-01-01"
# Athena stops a query that scans more (the whole catalogue is small JSON files).
BYTES_SCANNED_CUTOFF = 10 * 1024**3

_JSON_SERDE = "org.openx.data.jsonserde.JsonSerDe"
_TEXT_IN = "org.apache.hadoop.mapred.TextInputFormat"
_TEXT_OUT = "org.apache.hadoop.hive.ql.io.HiveIgnoreKeyTextOutputFormat"

S, A, I, D = "string", "array<string>", "int", "double"
# Common to the register and the status records
_RUN_COLUMNS = (
    ("run_id", S),
    ("stage", S),
    ("job", S),
    ("bucket", S),
    ("region", S),
    ("pii", S),
    ("pii_out", S),
    ("label", S),
    ("dataset", S),
    ("deadline_at", S),
    ("sources", A),
    ("drive_ids", A),
    ("clip_ids", A),
    ("scene_ids", A),
    ("parents", A),
)
STATUS_COLUMNS = _RUN_COLUMNS + (
    ("status", S),
    ("verdict", S),
    ("backend", S),
    ("attempt", I),
    ("code_sha", S),
    ("reason", S),
    ("started_at", S),
    ("ended_at", S),
    ("updated_at", S),
    ("instance_id", S),
    ("instance_type", S),
    ("batch_job_id", S),
    ("sfn_execution", S),
    ("slurm_job_id", S),
)
RUNS_COLUMNS = _RUN_COLUMNS + (("allocated_at", S),)
DRIVES_COLUMNS = (
    ("drive_id", S),
    ("source", S),
    ("status", S),
    ("erasure_id", S),
    ("vehicle_id", S),
    ("platform", S),
    ("variant", S),
    ("campaign", S),
    ("date", S),
    ("month", S),
    ("country", S),
    ("region", S),
    ("time_of_day", S),
    ("duration_s", D),
)


class QueryStack(Stack):
    def __init__(
        self, scope: Construct, cid: str, *, lake: Store, catalog_start: str = CATALOG_START, **kwargs
    ) -> None:
        super().__init__(scope, cid, **kwargs)
        bucket_name, key_arn = lake.ref(self)

        database = glue.CfnDatabase(
            self,
            "Database",
            catalog_id=self.account,
            database_input=glue.CfnDatabase.DatabaseInputProperty(
                name=DATABASE, description="The catalogue of the pai-auto data lake (status, runs, drives)"
            ),
        )
        database.apply_removal_policy(RemovalPolicy.DESTROY)

        # Results go to the data lake under its key: they hold record fields, never payload.
        workgroup = athena.CfnWorkGroup(
            self,
            "WorkGroup",
            name=WORKGROUP,
            recursive_delete_option=True,
            work_group_configuration=athena.CfnWorkGroup.WorkGroupConfigurationProperty(
                enforce_work_group_configuration=True,
                publish_cloud_watch_metrics_enabled=True,
                bytes_scanned_cutoff_per_query=BYTES_SCANNED_CUTOFF,
                result_configuration=athena.CfnWorkGroup.ResultConfigurationProperty(
                    output_location=f"s3://{bucket_name}/athena-results/{WORKGROUP}/",
                    encryption_configuration=athena.CfnWorkGroup.EncryptionConfigurationProperty(
                        encryption_option="SSE_KMS", kms_key=key_arn
                    ),
                ),
            ),
        )
        workgroup.apply_removal_policy(RemovalPolicy.DESTROY)

        dt = {
            "projection.dt.type": "date",
            "projection.dt.format": "yyyy-MM-dd",
            "projection.dt.range": f"{catalog_start},NOW",
        }
        stage = {"projection.stage.type": "enum", "projection.stage.values": ",".join(layout.STATUS_STAGES)}
        for name, prefix, columns, projection, partitions in (
            ("status", "catalog/status/", STATUS_COLUMNS, {**stage, **dt}, ("stage", "dt")),
            ("runs", "catalog/runs/", RUNS_COLUMNS, dt, ("dt",)),
            ("drives", "catalog/drives/", DRIVES_COLUMNS, {}, ()),
        ):
            location = f"s3://{bucket_name}/{prefix}"
            params = {"EXTERNAL": "TRUE", "classification": "json"}
            if projection:
                params.update(projection, **{"projection.enabled": "true"})
                params["storage.location.template"] = location + "".join(f"{p}=${{{p}}}/" for p in partitions)
            table = glue.CfnTable(
                self,
                f"Table{name.capitalize()}",
                catalog_id=self.account,
                database_name=DATABASE,
                table_input=glue.CfnTable.TableInputProperty(
                    name=name,
                    table_type="EXTERNAL_TABLE",
                    parameters=params,
                    partition_keys=[glue.CfnTable.ColumnProperty(name=p, type=S) for p in partitions],
                    storage_descriptor=glue.CfnTable.StorageDescriptorProperty(
                        location=location,
                        input_format=_TEXT_IN,
                        output_format=_TEXT_OUT,
                        columns=[glue.CfnTable.ColumnProperty(name=c, type=t) for c, t in columns],
                        serde_info=glue.CfnTable.SerdeInfoProperty(
                            serialization_library=_JSON_SERDE, parameters={"case.insensitive": "true"}
                        ),
                    ),
                ),
            )
            table.add_dependency(database)
            table.apply_removal_policy(RemovalPolicy.DESTROY)

        ssm_contract.publish(self, "query", "glue-database", DATABASE)
