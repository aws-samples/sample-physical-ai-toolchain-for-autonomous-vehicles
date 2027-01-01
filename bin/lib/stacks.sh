# shellcheck shell=bash
# =============================================================================
# stacks.sh — the CDK stack IDs and their -c gates (app.py defines them; tests/test_deploy.py compares with the synth)
# It must run on bash 3.2 (the macOS default): no associative arrays.
# =============================================================================

# <stack ID>:<gate>. An empty gate: the default set, which ops=false and lakeCacheFill=false shrink
# (docs/deploy-and-run.md).
PAI_STACK_GATES="
PhysicalAiAutoNetwork:
PhysicalAiAutoDataLake:
PhysicalAiAutoIngest:
PhysicalAiAutoLakeCacheFill:
PhysicalAiAutoQuery:
PhysicalAiAutoArtifacts:
PhysicalAiAutoBase:
PhysicalAiAutoNuRec:
PhysicalAiAutoAlpaSim:
PhysicalAiAutoTransfer:
PhysicalAiAutoAlpamayo:
PhysicalAiAutoGpuBatch:
PhysicalAiAutoDesktop:
PhysicalAiAutoOps:
PhysicalAiAutoSearch:search
PhysicalAiAutoSearchRuntime:searchRuntime
PhysicalAiAutoLineage:lineage
PhysicalAiAutoHyperPod:hyperpod
PhysicalAiAutoCurate:curate
PhysicalAiAutoAutolabel:autolabel
PhysicalAiAutoAnnotation:annotationRender
PhysicalAiAutoAutolabelTrain:autolabelTrain
PhysicalAiAutoTransferMultiview:transferMultiview
PhysicalAiAutoCosmos3:cosmos3
PhysicalAiAutoAlpamayoExport:alpamayoExport
PhysicalAiAutoRolloutJudge:rolloutJudge
PhysicalAiAutoCacheFill:cacheFill
PhysicalAiAutoOrchestration:orchestration
PhysicalAiAutoTracking:tracking
PhysicalAiAutoScenario:scenario
"
# The stacks of the data lake region. A network stack is in every region, every other stack in a GPU region: the
# names do not tell (docs/naming-conventions.md).
PAI_DATA_LAKE_STACKS="PhysicalAiAutoDataLake PhysicalAiAutoIngest PhysicalAiAutoLakeCacheFill PhysicalAiAutoQuery PhysicalAiAutoSearch PhysicalAiAutoSearchRuntime PhysicalAiAutoLineage"

# Gated stacks with a standing cost: a deploy that creates one needs CONFIRM=1. PhysicalAiAutoTracking (the MLflow
# App) stays until a bill confirms that AWS charges nothing extra for it (docs/cost-model.md).
PAI_STANDING_COST_STACKS="PhysicalAiAutoLineage PhysicalAiAutoHyperPod PhysicalAiAutoTracking"
# <gate>:<stack>:<marker> of the gates that add a standing cost to a stack. Without the marker (a contract name), a
# deploy with the gate on needs CONFIRM=1. The scheduled Outer loop runs GPU instances at each start.
PAI_STANDING_COST_GATES="flywheelSchedule:PhysicalAiAutoOrchestration:orchestration/flywheel-outer-state-machine-arn"

# <gate>:<the gate it needs to synth>. infra deploy adds both.
PAI_GATE_NEEDS="searchRuntime:search"

# The stacks besides PhysicalAiAutoBase whose roles read the secrets of SecretsKey (stacks/base_stack.py). They get
# kms:Decrypt at their own deploy, so bin/deploy.sh checks the order of a secretsKey switch. tests/test_deploy.py
# compares the list with the synth.
# pragma: allowlist nextline secret  stack names, not a secret
PAI_SECRETS_READERS="PhysicalAiAutoGpuBatch PhysicalAiAutoDesktop PhysicalAiAutoHyperPod PhysicalAiAutoCosmos3 PhysicalAiAutoAnnotation PhysicalAiAutoAlpamayoExport PhysicalAiAutoAutolabelTrain PhysicalAiAutoCacheFill PhysicalAiAutoIngest"

# <stack>:<the stack whose SSM contract it reads at deploy time>, named with it in a deploy: an older version can lack
# the keys. A needed stack that does not exist yet needs CONFIRM=1.
PAI_STACK_NEEDS="PhysicalAiAutoSearchRuntime:PhysicalAiAutoSearch"
# The same while a gate is on, <gate>:<stack>:<needed stack>:<contract key>: named while the deployed needed stack
# lacks the key. The scheduled Outer loop's notice publishes with the Ops topic's key.
PAI_GATE_STACK_NEEDS="flywheelSchedule:PhysicalAiAutoOrchestration:PhysicalAiAutoOps:ops/alerts-key-arn"

# Attach to an existing VPC: the pai.toml [network] keys (refused in FLAGS), the stack that makes a VPC without them,
# and <stack>:<contract component> of the stacks that publish their VPC. tests/test_network_attach.py compares them
# with app.py (docs/design/network-attach.md).
PAI_NETWORK_KEYS="vpcId vpcPrivateSubnets"
PAI_NETWORK_STACKS="PhysicalAiAutoNetwork"
# The storage that a deployment brings (stacks/storage.py BYO_KEYS): pai.toml [storage] only. A deploy without them
# would make the bucket.
PAI_STORAGE_KEYS="dataLakeBucket dataLakeKeyArn restrictedBucket restrictedKeyArn artifactsBucket artifactsKeyArn"
PAI_ATTACH_STACKS="PhysicalAiAutoIngest:ingest PhysicalAiAutoBase:base"

pai_stack_gate() {   # $1 = stack ID (a -<region> suffix is allowed) -> gate (empty: default set. Exit 1: unknown.)
  local id="${1%%-*}" line
  for line in $PAI_STACK_GATES; do
    [ "${line%%:*}" = "$id" ] && { echo "${line#*:}"; return 0; }
  done
  return 1
}

pai_gated_stacks() {   # the stack IDs that have a gate (one per line)
  local line
  for line in $PAI_STACK_GATES; do
    [ -n "${line#*:}" ] && echo "${line%%:*}"
  done
}

pai_gate_needs() {   # $1 = gate -> the gate it needs to synth
  local line
  for line in $PAI_GATE_NEEDS; do
    [ "${line%%:*}" = "$1" ] && echo "${line#*:}"
  done
  return 0
}

pai_stack_needs() {   # $1 = stack ID -> the stack to name with it in a deploy
  local line
  for line in $PAI_STACK_NEEDS; do
    [ "${line%%:*}" = "$1" ] && echo "${line#*:}"
  done
  return 0
}
