#!/bin/bash
# =============================================================================
# smoke.sh — read-only smoke test after a deploy (smoke): tens of seconds, no GPU
#
# It checks the deployed stacks only (others are a SKIP): their resources and uploads, the AMI of each launch
# template's $Latest (a retired DLAMI) and the SSM contract (a missing key is a WARN).
#
# env: REGION (the GPU stacks) / SRC_REGION (the data lake, default REGION)
# Exit codes: bin/lib/checks.sh (0 = no FAIL / 10 = all SKIP / 4 = a FAIL / 2 = a precondition is missing)
# =============================================================================
set -uo pipefail
cd "$(dirname "$0")/.." || exit 1
# shellcheck source=bin/lib/checks.sh
. bin/lib/checks.sh
. bin/lib/cli.sh

[ $# -eq 0 ] || { echo "usage: bin/smoke.sh   (env: REGION, SRC_REGION)" >&2; exit 1; }
require_aws
resolve_regions

head_bucket() {   # <region> <bucket> <label>
  if [ -z "$2" ] || [ "$2" = None ]; then fail "$3: bucket name not resolved"; return 1; fi
  if aws s3api head-bucket --region "$1" --bucket "$2" >/dev/null 2>&1; then pass "$3: s3://$2 reachable"
  else fail "$3: head-bucket s3://$2 failed"; return 1; fi
}

# An API failure is reported apart from "missing", so that it does not look like a redeploy is needed.
queue_ok() {   # <region> <queue> <label>
  local st
  st=$(aws batch describe-job-queues --region "$1" --job-queues "$2" \
    --query 'jobQueues[0].[state,status]' --output text 2>/dev/null) || { fail "$3: describe-job-queues failed"; return; }
  if [ "$st" = "$(printf 'ENABLED\tVALID')" ]; then pass "$3: queue $2 ENABLED/VALID"; else fail "$3: queue $2 is '${st:-missing}'"; fi
}

jobdef_ok() {   # <region> <name> <label>
  local n
  n=$(aws batch describe-job-definitions --region "$1" --job-definition-name "$2" --status ACTIVE \
    --query 'length(jobDefinitions)' --output text 2>/dev/null) || { fail "$3: describe-job-definitions failed"; return; }
  if [ "${n:-0}" -ge 1 ] 2>/dev/null; then pass "$3: job definition $2 ACTIVE"; else fail "$3: no ACTIVE job definition $2"; fi
}

lt_ok() {   # <region> <stack> <output-key>
  local lt ami st
  lt=$(stack_output "$1" "$2" "$3")
  if [ -z "$lt" ] || [ "$lt" = None ]; then fail "$2: output $3 missing"; return; fi
  ami=$(aws ec2 describe-launch-template-versions --region "$1" --launch-template-id "$lt" --versions '$Latest' \
    --query 'LaunchTemplateVersions[0].LaunchTemplateData.ImageId' --output text 2>/dev/null) \
    || { fail "$2: describe-launch-template-versions failed for $lt"; return; }
  if [ -z "$ami" ] || [ "$ami" = None ]; then fail "$2: launch template $lt has no image"; return; fi
  local err; err=$(mktemp "${TMPDIR:-/tmp}/pai-smoke.XXXXXX")
  if st=$(aws ec2 describe-images --region "$1" --image-ids "$ami" --query 'Images[0].State' --output text 2>"$err"); then
    case "$st" in
      available) pass "$2: $lt \$Latest -> $ami available" ;;
      None|"") fail "$2: $lt \$Latest image $ami no longer exists — redeploy the stack to pick up the current DLAMI" ;;
      *) fail "$2: $lt \$Latest image $ami is '$st'" ;;
    esac
  elif grep -q InvalidAMIID "$err"; then
    fail "$2: $lt \$Latest image $ami no longer exists — redeploy the stack to pick up the current DLAMI"
  else
    fail "$2: describe-images failed for $ami"
  fi
  rm -f "$err"
}

param_ok() {   # <region> <name> <label>
  local t
  t=$(param_exists "$1" "$2")
  case "$t" in
    ERROR) fail "$3: describe-parameters failed" ;;
    "") fail "$3: $2 missing" ;;
    *) pass "$3: $2 exists ($t)" ;;
  esac
}

check_lt_stacks() {   # <Stack:OutputKey>...
  local SK C
  for SK in "$@"; do
    report_stack "$REGION" "${SK%%:*}" || continue
    lt_ok "$REGION" "${SK%%:*}" "${SK#*:}"
    C=$(echo "${SK%%:*}" | sed 's/^PhysicalAiAuto//' | tr '[:upper:]' '[:lower:]')   # PhysicalAiAutoNuRec -> nurec
    contract_ok "$REGION" "$C" "${SK%%:*}" launch-template-id
  done
}

# No network stack in attach mode: the stacks then publish the attached VPC themselves
for R in $(printf '%s\n' "$SRC_REGION" "$REGION" | awk '!seen[$0]++'); do
  section "PhysicalAiAutoNetwork ($R)"
  report_stack "$R" PhysicalAiAutoNetwork && contract_ok "$R" network PhysicalAiAutoNetwork vpc-id private-subnet-ids
done

section "PhysicalAiAutoDataLake ($SRC_REGION)"
if report_stack "$SRC_REGION" PhysicalAiAutoDataLake; then
  LAKE_B=$(stack_output "$SRC_REGION" PhysicalAiAutoDataLake DataLakeBucket)
  if head_bucket "$SRC_REGION" "$LAKE_B" PhysicalAiAutoDataLake; then
    # The run register is write-once: the bucket policy denies an overwrite of catalog/runs/*
    POL=$(aws s3api get-bucket-policy --region "$SRC_REGION" --bucket "$LAKE_B" --query Policy --output text 2>/dev/null) \
      || POL=""
    case "$POL" in
      *DenyRegisterOverwrite*) pass "PhysicalAiAutoDataLake: the run register is write-once (DenyRegisterOverwrite)" ;;
      "") warn "PhysicalAiAutoDataLake: cannot read the bucket policy of s3://$LAKE_B (s3:GetBucketPolicy)" ;;
      *) warn "PhysicalAiAutoDataLake: s3://$LAKE_B has no DenyRegisterOverwrite statement (a bucket that pai.toml brings sets its own policy)" ;;
    esac
    # With S3 Metadata on the bucket, the contract has the region's key
    if aws s3api get-bucket-metadata-configuration --region "$SRC_REGION" --bucket "$LAKE_B" >/dev/null 2>&1; then
      contract_ok "$SRC_REGION" datalake PhysicalAiAutoDataLake metadata-key-arn
    fi
  fi
  head_bucket "$SRC_REGION" "$(stack_output "$SRC_REGION" PhysicalAiAutoDataLake RestrictedBucket)" PhysicalAiAutoDataLake
  contract_ok "$SRC_REGION" datalake PhysicalAiAutoDataLake bucket key-arn restricted-bucket restricted-key-arn
fi

section "PhysicalAiAutoIngest ($SRC_REGION)"
if report_stack "$SRC_REGION" PhysicalAiAutoIngest; then
  queue_ok "$SRC_REGION" "$(stack_output "$SRC_REGION" PhysicalAiAutoIngest JobQueueName)" PhysicalAiAutoIngest
  JD=$(stack_output "$SRC_REGION" PhysicalAiAutoIngest JobDefinitionName)   # an ARN or name:revision
  JD=${JD##*/}; jobdef_ok "$SRC_REGION" "${JD%%:*}" PhysicalAiAutoIngest
  contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest vpc-id private-subnet-ids \
    job-queue-name job-definition split-job-definition
  if [ -n "$(stack_output "$SRC_REGION" PhysicalAiAutoIngest CaptionJobQueue | grep -v None)" ]; then   # autoCaption
    contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest caption-job-queue caption-spot-job-queue caption-job-definition \
      caption-state-machine-arn caption-image-tag
    # -c captionTags=true: the marker of the deploy guard (bin/lib/checklist.py CHANGES)
    param_present "$SRC_REGION" /pai-auto/ingest/caption-tags \
      && contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest caption-tags
  fi
  RQ=$(stack_output "$SRC_REGION" PhysicalAiAutoIngest RecordingJobQueue | grep -v None)
  if [ -n "$RQ" ]; then   # -c recordings=true
    queue_ok "$SRC_REGION" "$RQ" PhysicalAiAutoIngest
    JD=$(stack_output "$SRC_REGION" PhysicalAiAutoIngest NcoreJobDefinition)
    JD=${JD##*/}; jobdef_ok "$SRC_REGION" "${JD%%:*}" PhysicalAiAutoIngest
    contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest recording-job-queue ncore-job-definition ncore-export-job-definition \
      ncore-samples-job-definition
  fi
  if [ -n "$(stack_output "$SRC_REGION" PhysicalAiAutoIngest DatasetImportJobQueue | grep -v None)" ]; then   # -c datasetImport=true
    contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest dataset-import-job-queue dataset-import-job-definition
  fi
  if [ -n "$(stack_output "$SRC_REGION" PhysicalAiAutoIngest AnonymiseJobQueue | grep -v None)" ]; then   # -c anonymise=true
    contract_ok "$SRC_REGION" ingest PhysicalAiAutoIngest anonymise-job-queue anonymise-spot-job-queue \
      anonymise-job-definition anonymise-state-machine-arn
    # The operator uploads these; without them each upload's anonymisation fails (docs/components.md).
    LAKE=$(stack_output "$SRC_REGION" PhysicalAiAutoDataLake DataLakeBucket)
    for K in face.jit lp.jit test_face_image.png test_lp_image.png; do
      if aws s3api head-object --region "$SRC_REGION" --bucket "$LAKE" --key "models/anonymise/egoblur-gen2/$K" >/dev/null 2>&1
      then pass "PhysicalAiAutoIngest: models/anonymise/egoblur-gen2/$K present"
      else fail "PhysicalAiAutoIngest: models/anonymise/egoblur-gen2/$K missing (model setup: docs/components.md)"; fi
    done
  fi
fi

section "PhysicalAiAutoQuery ($SRC_REGION)"
if report_stack "$SRC_REGION" PhysicalAiAutoQuery; then
  contract_ok "$SRC_REGION" query PhysicalAiAutoQuery glue-database
fi

section "PhysicalAiAutoLakeCacheFill ($SRC_REGION)"
# A caption path needs it, so its absence is a FAIL, not a SKIP: no caption is stored (docs/design/cache-fill.md D2).
CAPTIONS=""
if [ -n "$(stack_output "$SRC_REGION" PhysicalAiAutoIngest CaptionJobQueue | grep -v None)" ]; then
  CAPTIONS="the Batch caption job of PhysicalAiAutoIngest"
else
  # A variable, not a pipe: under pipefail, aws takes SIGPIPE when grep -q exits at the first match
  HP_TEMPLATE=$(aws cloudformation get-template --region "$REGION" --stack-name PhysicalAiAutoHyperPod \
    --query TemplateBody --output json 2>/dev/null)
  ! grep -q DataLakeCuratorWordLists <<<"$HP_TEMPLATE" || CAPTIONS="the HyperPod captions of PhysicalAiAutoHyperPod ($REGION)"
fi
if [ -n "$CAPTIONS" ] && [ "$(stack_status "$SRC_REGION" PhysicalAiAutoLakeCacheFill)" = NONE ]; then
  fail "PhysicalAiAutoLakeCacheFill ($SRC_REGION): not deployed while $CAPTIONS is: no caption is stored without its word lists ($(pai_cli) infra deploy PhysicalAiAutoLakeCacheFill --region $SRC_REGION)"
elif report_stack "$SRC_REGION" PhysicalAiAutoLakeCacheFill; then
  N=$(aws codebuild batch-get-projects --region "$SRC_REGION" --names pai-auto-lake-cache-fill \
    --query 'length(projects)' --output text 2>/dev/null)
  if [ "$N" = 1 ]; then pass "PhysicalAiAutoLakeCacheFill: project exists"; else fail "PhysicalAiAutoLakeCacheFill: project missing"; fi
  contract_ok "$SRC_REGION" lake-cache-fill PhysicalAiAutoLakeCacheFill project-name hf-secret-arn
fi

section "PhysicalAiAutoArtifacts ($REGION)"
BUCKET=""
if report_stack "$REGION" PhysicalAiAutoArtifacts; then
  BUCKET=$(stack_output "$REGION" PhysicalAiAutoArtifacts ArtifactsBucket)
  head_bucket "$REGION" "$BUCKET" PhysicalAiAutoArtifacts || BUCKET=""
  contract_ok "$REGION" artifacts PhysicalAiAutoArtifacts bucket key-arn
  if [ -n "$BUCKET" ] && aws s3api get-bucket-metadata-configuration --region "$REGION" --bucket "$BUCKET" >/dev/null 2>&1; then
    contract_ok "$REGION" artifacts PhysicalAiAutoArtifacts metadata-key-arn
  fi
fi

section "PhysicalAiAutoBase ($REGION)"
if report_stack "$REGION" PhysicalAiAutoBase; then
  if [ -n "$BUCKET" ]; then
    for K in code/scripts/run_alpasim.sh code/scripts/run_nurec.sh code/config/alpamayo_job.env; do
      if aws s3api head-object --region "$REGION" --bucket "$BUCKET" --key "$K" >/dev/null 2>&1; then pass "PhysicalAiAutoBase: $K deployed"
      else fail "PhysicalAiAutoBase: $K missing (BucketDeployment)"; fi
    done
  fi
  SECRET=$(stack_resource "$REGION" PhysicalAiAutoBase NgcApiKey AWS::SecretsManager::Secret)
  if aws secretsmanager describe-secret --region "$REGION" --secret-id "$SECRET" >/dev/null 2>&1; then pass "PhysicalAiAutoBase: NGC secret exists"
  else fail "PhysicalAiAutoBase: NGC secret not found"; fi
  SECRET=$(stack_resource "$REGION" PhysicalAiAutoBase HfToken AWS::SecretsManager::Secret)
  if aws secretsmanager describe-secret --region "$REGION" --secret-id "$SECRET" >/dev/null 2>&1; then pass "PhysicalAiAutoBase: HF secret exists"
  else fail "PhysicalAiAutoBase: HF secret not found (redeploy PhysicalAiAutoBase)"; fi
  if [ -n "$(stack_output "$REGION" PhysicalAiAutoBase CacheFileSystemId | grep -v None)" ]; then
    param_ok "$REGION" /pai-auto/base/cache-fs-id PhysicalAiAutoBase
    param_ok "$REGION" /pai-auto/base/runs-fs-id PhysicalAiAutoBase
    contract_ok "$REGION" base PhysicalAiAutoBase cache-fs-id runs-fs-id
  else
    skip "PhysicalAiAutoBase: S3 Files disabled ([tools.cache] enabled = false)"
  fi
  contract_ok "$REGION" base PhysicalAiAutoBase ngc-secret-arn hf-secret-arn vpc-id private-subnet-ids gpu-sg-id \
    preflight-check-function gpu-instance-role-arn alpasim-instance-role-arn cache-mode environment cost-center gpu-regions
  if [ -n "$(stack_output "$REGION" PhysicalAiAutoBase DataLakeClipsBucket | grep -v None)" ]; then   # -c dataLakeRead=true
    contract_ok "$REGION" base PhysicalAiAutoBase data-lake-clips-bucket
  fi
  # -c secretsKey (on by default): PhysicalAiAutoGpuBatch reads the key of the secrets here
  if [ -n "$(stack_resource "$REGION" PhysicalAiAutoBase SecretsKey AWS::KMS::Key | grep -v None)" ]; then
    contract_ok "$REGION" base PhysicalAiAutoBase secrets-key-arn
  fi
fi

# With a Flywheel spec, a WARN for a live version that is not approved
flywheel_check "$REGION" "${BUCKET:-}"

section "Launch templates ($REGION)"
check_lt_stacks PhysicalAiAutoNuRec:LaunchTemplateId PhysicalAiAutoAlpamayo:LaunchTemplateId PhysicalAiAutoAlpaSim:LaunchTemplateId \
  PhysicalAiAutoTransfer:TransferLtId PhysicalAiAutoDesktop:LaunchTemplateId
# -c search=true -c dataLakeRead=true (the desktop's FiftyOne search plugin)
param_present "$REGION" /pai-auto/desktop/search-results-bucket \
  && contract_ok "$REGION" desktop PhysicalAiAutoDesktop search-results-bucket
# -c desktopBedrock=true
param_present "$REGION" /pai-auto/desktop/bedrock-models \
  && contract_ok "$REGION" desktop PhysicalAiAutoDesktop bedrock-models
# -c autolabelTrain=true: the component is autolabel-train (the stack name does not give it)
if report_stack "$REGION" PhysicalAiAutoAutolabelTrain; then
  lt_ok "$REGION" PhysicalAiAutoAutolabelTrain LaunchTemplateId
  contract_ok "$REGION" autolabel-train PhysicalAiAutoAutolabelTrain launch-template-id instance-role-arn
fi

section "PhysicalAiAutoGpuBatch ($REGION)"
if report_stack "$REGION" PhysicalAiAutoGpuBatch; then
  queue_ok "$REGION" pai-auto-gpu PhysicalAiAutoGpuBatch
  CES=$(aws batch describe-job-queues --region "$REGION" --job-queues pai-auto-gpu \
    --query 'jobQueues[0].computeEnvironmentOrder[].computeEnvironment' --output text 2>/dev/null)
  for CE in $CES; do
    ST=$(aws batch describe-compute-environments --region "$REGION" --compute-environments "$CE" \
      --query 'computeEnvironments[0].[state,status]' --output text 2>/dev/null)
    if [ "$ST" = "$(printf 'ENABLED\tVALID')" ]; then pass "PhysicalAiAutoGpuBatch: ${CE##*/} ENABLED/VALID"
    else fail "PhysicalAiAutoGpuBatch: ${CE##*/} is '${ST:-missing}'"; fi
  done
  jobdef_ok "$REGION" pai-auto-nurecavbatch PhysicalAiAutoGpuBatch
  jobdef_ok "$REGION" pai-auto-alpasimbatch PhysicalAiAutoGpuBatch
  contract_ok "$REGION" gpu-batch PhysicalAiAutoGpuBatch job-queue-name alpasim-job-definition \
    nurec-av-job-definition transfer-job-definition spot-job-queue-name ondemand-job-queue-name \
    transfer-spot-job-queue-name transfer-ondemand-job-queue-name
fi

section "Flag-gated stacks"
if report_stack "$SRC_REGION" PhysicalAiAutoSearch; then
  lt_ok "$SRC_REGION" PhysicalAiAutoSearch EmbedLaunchTemplate
  # An AWS CLI without the s3vectors commands cannot tell: a WARN
  IDX=$(stack_output "$SRC_REGION" PhysicalAiAutoSearch VectorIndexArn)
  if [ -z "$IDX" ] || [ "$IDX" = None ]; then fail "PhysicalAiAutoSearch: no VectorIndexArn output (the S3 Vectors index)"
  elif aws s3vectors get-index --region "$SRC_REGION" --index-arn "$IDX" --query 'index.indexName' --output text \
       >/dev/null 2>&1; then pass "PhysicalAiAutoSearch: S3 Vectors index ${IDX##*:bucket/}"
  else warn "PhysicalAiAutoSearch: S3 Vectors index ${IDX##*:bucket/} not readable (an AWS CLI without s3vectors, or no read permission)"; fi
  contract_ok "$SRC_REGION" search PhysicalAiAutoSearch embed-launch-template-id vector-bucket-name vector-index-arn \
    vector-index-name vector-indexes vector-index-arns vector-key-arn embed-job-queue embed-spot-job-queue \
    embed-job-definition embed-state-machine-arn
  if [ -n "$(stack_output "$SRC_REGION" PhysicalAiAutoSearch TagsFunctionName | grep -v None)" ]; then   # -c searchTags=true
    contract_ok "$SRC_REGION" search PhysicalAiAutoSearch tags-function-name tags-failed-queue-url tags-model-id
  fi
fi
if report_stack "$SRC_REGION" PhysicalAiAutoSearchRuntime; then   # -c searchRuntime=true
  contract_ok "$SRC_REGION" search-runtime PhysicalAiAutoSearchRuntime runtime-arn role-arn
fi
if report_stack "$SRC_REGION" PhysicalAiAutoLineage; then
  CL=$(stack_resource "$SRC_REGION" PhysicalAiAutoLineage LineageGraph AWS::Neptune::DBCluster)
  ST=$(aws neptune describe-db-clusters --region "$SRC_REGION" --db-cluster-identifier "$CL" \
    --query 'DBClusters[0].Status' --output text 2>/dev/null)
  if [ "$ST" = available ]; then pass "PhysicalAiAutoLineage: Neptune $CL available"; else fail "PhysicalAiAutoLineage: Neptune $CL is '${ST:-missing}'"; fi
  contract_ok "$SRC_REGION" lineage PhysicalAiAutoLineage table-bucket-arn neptune-endpoint athena-workgroup
fi
if report_stack "$REGION" PhysicalAiAutoHyperPod; then
  ST=$(aws sagemaker describe-cluster --region "$REGION" --cluster-name pai-auto-hyperpod \
    --query 'ClusterStatus' --output text 2>/dev/null)
  if [ "$ST" = InService ]; then pass "PhysicalAiAutoHyperPod: InService"; else fail "PhysicalAiAutoHyperPod: '${ST:-missing}'"; fi
  contract_ok "$REGION" hyperpod PhysicalAiAutoHyperPod cluster-name
fi
# -c tracking=true (docs/deploy-and-run.md)
if report_stack "$REGION" PhysicalAiAutoTracking; then
  ARN=$(stack_output "$REGION" PhysicalAiAutoTracking TrackingUri)
  ST=$(aws sagemaker describe-mlflow-app --region "$REGION" --arn "$ARN" --query Status --output text 2>/dev/null)
  case "$ST" in
    Created|Updated) pass "PhysicalAiAutoTracking: MLflow App $ST" ;;
    *) fail "PhysicalAiAutoTracking: MLflow App is '${ST:-missing}'" ;;
  esac
  contract_ok "$REGION" tracking PhysicalAiAutoTracking tracking-uri results
fi
# -c scenario=true
if report_stack "$REGION" PhysicalAiAutoScenario; then
  contract_ok "$REGION" scenario PhysicalAiAutoScenario job-queue job-definition code-sha256 image-tag
fi
check_lt_stacks PhysicalAiAutoCurate:CurateLtId PhysicalAiAutoAutolabel:LaunchTemplateId
# -c annotationRender=true
if report_stack "$REGION" PhysicalAiAutoAnnotation; then
  lt_ok "$REGION" PhysicalAiAutoAnnotation LaunchTemplateId
  contract_ok "$REGION" annotation PhysicalAiAutoAnnotation launch-template-id instance-role-arn
fi
# -c transferMultiview=true: the contract component is transfer-mv (the stack name does not give it)
if report_stack "$REGION" PhysicalAiAutoTransferMultiview; then
  lt_ok "$REGION" PhysicalAiAutoTransferMultiview TransferMultiviewLtId
  contract_ok "$REGION" transfer-mv PhysicalAiAutoTransferMultiview launch-template-id
fi
# -c cosmos3=true
if report_stack "$REGION" PhysicalAiAutoCosmos3; then
  lt_ok "$REGION" PhysicalAiAutoCosmos3 LaunchTemplateId
  contract_ok "$REGION" cosmos3 PhysicalAiAutoCosmos3 launch-template-id instance-role-arn
fi
# -c alpamayoExport=true
if report_stack "$REGION" PhysicalAiAutoAlpamayoExport; then
  lt_ok "$REGION" PhysicalAiAutoAlpamayoExport LaunchTemplateId
  contract_ok "$REGION" alpamayo-export PhysicalAiAutoAlpamayoExport launch-template-id instance-role-arn
fi
# -c rolloutJudge=true
if report_stack "$REGION" PhysicalAiAutoRolloutJudge; then
  lt_ok "$REGION" PhysicalAiAutoRolloutJudge LaunchTemplateId
  contract_ok "$REGION" rollout-judge PhysicalAiAutoRolloutJudge launch-template-id instance-role-arn
fi

if report_stack "$REGION" PhysicalAiAutoCacheFill; then
  N=$(aws codebuild batch-get-projects --region "$REGION" --names pai-auto-cache-fill \
    --query 'length(projects)' --output text 2>/dev/null)
  if [ "$N" = 1 ]; then pass "PhysicalAiAutoCacheFill: project exists"; else fail "PhysicalAiAutoCacheFill: project missing"; fi
  contract_ok "$REGION" cache-fill PhysicalAiAutoCacheFill project-name
fi
if report_stack "$REGION" PhysicalAiAutoOrchestration; then
  contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration loop-state-machine-arn transfer-state-machine-arn \
    improve-loop-state-machine-arn transfer-stage-state-machine-arn nurec-stage-state-machine-arn \
    nurec-render-stage-state-machine-arn nurec-serve-stage-state-machine-arn alpasim-stage-state-machine-arn \
    alpagym-stage-state-machine-arn alpasim-env-stage-state-machine-arn \
    alpasim-library-state-machine-arn alpasim-library-report-sha256 runner-code-sha256
  # The state machine of a stage that a -c gate creates exists only if that stage's launch template exists.
  param_present "$REGION" /pai-auto/curate/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration curate-stage-state-machine-arn
  param_present "$REGION" /pai-auto/autolabel/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration autolabel-stage-state-machine-arn
  param_present "$REGION" /pai-auto/annotation/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration annotation-stage-state-machine-arn
  param_present "$REGION" /pai-auto/autolabel-train/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration autolabel-train-stage-state-machine-arn
  param_present "$REGION" /pai-auto/transfer-mv/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration transfer-mv-stage-state-machine-arn
  param_present "$REGION" /pai-auto/cosmos3/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration cosmos3-stage-state-machine-arn \
      cosmos3-wsm-stage-state-machine-arn cosmos3-auto-stage-state-machine-arn cosmos3-caption-stage-state-machine-arn \
      cosmos3-transfer-stage-state-machine-arn
  param_present "$REGION" /pai-auto/alpamayo-export/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration alpamayo-export-stage-state-machine-arn
  param_present "$REGION" /pai-auto/rollout-judge/launch-template-id \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration rollout-judge-stage-state-machine-arn
  # Only when [tools.flywheel] schedule turns the Outer loop on
  "${PYTHON:-python3}" -I bin/lib/checklist.py context 2>/dev/null | grep -qx "flywheelSchedule$(printf '\t')on" \
    && contract_ok "$REGION" orchestration PhysicalAiAutoOrchestration flywheel-outer-state-machine-arn
fi

section "PhysicalAiAutoOps ($REGION)"
if report_stack "$REGION" PhysicalAiAutoOps; then
  contract_ok "$REGION" ops PhysicalAiAutoOps alerts-topic-arn alerts-key-arn dashboard-name
fi

finish
