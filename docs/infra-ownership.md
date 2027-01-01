# Infrastructure ownership: CDK only

Only the CDK app creates and changes infrastructure. Scripts run workloads and move data. This page is for contributors:
it lists the few writes that scripts can still do, and what to do when you add one.

- **A setting that changes infrastructure** is a CDK setting in `pai.toml`.
- **A script call that changes a resource** fails `tests/test_repo_hygiene.py`. Move the resource into its stack. Only a
  call of a category below can go into the test's allowlist and the table instead. Calls on object data do not count.
- **A call that you remove:** remove its allowlist entry and its row too.
- **An `ec2 run-instances` call** uses `--launch-template`, with no image, security group, instance profile or public
  IP. Only a desktop launch from the AMI that `pai desktop image` saved changes the image ID.

The categories are `workload`, `runtime artifact` (what a run keeps), `hand-set secret` (a value that must not be in
a template) and `teardown` (what `cdk destroy` keeps).

## Allowlisted CLI and SDK writes

| Script | Call | Category | What it writes |
|---|---|---|---|
| `bin/bootstrap-secrets.sh` | `aws secretsmanager put-secret-value` | hand-set secret | The values of the CDK-made secrets `NgcApiKey` and `HfToken`, and `LakeHfToken` in the data-lake region |
| `bin/desktop.sh` | `aws ec2 create-image` | runtime artifact | `pai desktop image`: an AMI of the desktop, without model weights, dataset scenes or NGC images other than `nvidia/cuda` |
| `bin/desktop.sh` | `aws ssm put-parameter` | runtime artifact | `/pai-auto/desktop/ami-id`, the AMI that `pai desktop launch` starts from |
| `bin/desktop.sh` | `aws ec2 deregister-image` | runtime artifact | Older desktop AMIs beyond `--keep` |
| `bin/desktop.sh` | `aws ec2 delete-snapshot` | runtime artifact | Their snapshots |
| `bin/desktop.sh` | `aws ssm delete-parameter` | runtime artifact | The secrets of a desktop that it stops or terminates, and the password that `pai desktop image` locks |
| `scripts/desktop/lib.sh` | `aws ssm put-parameter` | hand-set secret | The desktop secrets `/pai-auto/desktop/<instance-id>/<key>`, on stdin. The workload roles cannot read them |
| `scripts/desktop/lib.sh` | `aws ssm delete-parameter` | hand-set secret | The same parameters, at each shutdown, stop and terminate |
| `bin/desktop.sh` | `aws ec2 modify-instance-attribute` | workload | The instance type of its own stopped persistent desktop, when there is no capacity and `--types` is given |
| `bin/track.sh` | `aws sagemaker create-presigned-mlflow-app-url` | workload | `pai track ui`: a single-use MLflow UI URL, to the terminal only |
| `containers/lineage/build_lineage.py` | `create_namespace` | runtime artifact | The Iceberg namespace in the CDK-made table bucket |
| `containers/lineage/build_lineage.py` | `create_table` | runtime artifact | Iceberg tables whose schema the builder owns |
| `containers/search/vector_index.py` | `update_metadata_configuration` | runtime artifact | The full-text fields of the CDK-made S3 Vectors index |
| `scripts/run_catalog.py` | `tag_version` | runtime artifact | `pai-pii` object tags on the versions of the run's own folder |
| `bin/teardown.sh` | `aws s3api delete-objects` | teardown | Empties the retained buckets, all versions |
| `bin/teardown.sh` | `aws s3api delete-bucket` | teardown | The retained buckets |
| `bin/teardown.sh` | `aws logs delete-log-group` | teardown | Retained log groups |
| `bin/teardown.sh` | `aws kms schedule-key-deletion` | teardown | Retained KMS keys (7-day window), after their buckets are gone |
| `bin/teardown.sh` | `aws s3tables delete-table` | teardown | Tables in the lineage table bucket, and the S3 Metadata tables `b_<bucket>` in the table bucket `aws-s3` |
| `bin/teardown.sh` | `aws s3tables delete-namespace` | teardown | Their namespaces |
| `bin/teardown.sh` | `aws ec2 delete-vpc-endpoints` | teardown | VPC endpoints that GuardDuty Runtime Monitoring creates in the stack VPCs |
| `bin/teardown.sh` | `aws ec2 delete-security-group` | teardown | The matching `GuardDutyManagedSecurityGroup*` |
| `bin/teardown.sh` | `aws ec2 deregister-image` | teardown | Desktop AMIs |
| `bin/teardown.sh` | `aws ec2 delete-snapshot` | teardown | Their snapshots |
| `bin/teardown.sh` | `aws ssm delete-parameter` | teardown | Hand-set parameters, `desktop/ami-id` and the desktop secrets |
