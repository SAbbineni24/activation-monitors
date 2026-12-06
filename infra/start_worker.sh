#!/bin/bash
# Start the spot A100 worker on Vertex AI (see worker.sh). Prints the job name.
set -euo pipefail
cd "$(dirname "$0")/.."
BUCKET=coms4995-fme-monitors-runs
gcloud storage cp infra/worker.sh gs://$BUCKET/worker.sh --quiet 2>/dev/null
cat > /tmp/vertex-worker.yaml <<Y
workerPoolSpecs:
- machineSpec: {machineType: a2-highgpu-1g, acceleratorType: NVIDIA_TESLA_A100, acceleratorCount: 1}
  replicaCount: 1
  diskSpec: {bootDiskType: pd-ssd, bootDiskSizeGb: 200}
  containerSpec:
    imageUri: vllm/vllm-openai:v0.29.0-cu129
    command: ["bash", "/gcs/$BUCKET/worker.sh"]
scheduling: {strategy: SPOT, timeout: 43200s}
Y
gcloud ai custom-jobs create --project coms4995-fme-monitors --region us-central1 --display-name worker --config /tmp/vertex-worker.yaml --format="value(name)" 2>/dev/null
