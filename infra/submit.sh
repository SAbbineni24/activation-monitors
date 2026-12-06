#!/bin/bash
# Copy code and prompts to the bucket and start a spot A100 job on Vertex AI.
# Usage: infra/submit.sh <run folder> <infra script> [args...]     e.g. infra/submit.sh pilot stage2.sh 25 200
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1 SCRIPT=$2; shift 2
PROJECT=coms4995-fme-monitors BUCKET=coms4995-fme-monitors-runs
IMAGE=vllm/vllm-openai:v0.29.0-cu129
gcloud storage cp -r scripts infra "gs://$BUCKET/$RUN/code/" --quiet 2>/dev/null
gcloud storage cp data/prompts.parquet "gs://$BUCKET/$RUN/data/prompts.parquet" --quiet 2>/dev/null
cat > /tmp/vertex-$RUN.yaml <<Y
workerPoolSpecs:
- machineSpec: {machineType: a2-highgpu-1g, acceleratorType: NVIDIA_TESLA_A100, acceleratorCount: 1}
  replicaCount: 1
  diskSpec: {bootDiskType: pd-ssd, bootDiskSizeGb: 200}
  containerSpec:
    imageUri: $IMAGE
    command: ["bash", "/gcs/$BUCKET/$RUN/code/infra/$SCRIPT", "/gcs/$BUCKET/$RUN"$(printf ', "%s"' "$@")]
scheduling: {strategy: SPOT, timeout: 21600s}
Y
gcloud ai custom-jobs create --project $PROJECT --region us-central1 --display-name "$RUN-$SCRIPT" --config /tmp/vertex-$RUN.yaml --format="value(name)" 2>/dev/null
