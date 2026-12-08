#!/bin/bash
# Queue one second-round task. Unlike queue.sh it uploads only the scripts, never data/prompts.parquet.
# Usage: infra/queue_v2.sh <run folder> <task name> '<command run inside scripts/>'
set -euo pipefail
cd "$(dirname "$0")/.."
RUN=$1 NAME=$2 CMD=$3 B=coms4995-fme-monitors-runs
TASK=$(date +%m%d-%H%M%S)-$RUN-$NAME.sh
gcloud storage cp scripts/*.py "gs://$B/$RUN/code/scripts/" --quiet 2>/dev/null
printf '%s\n' "set -euo pipefail" "export ROOT_DIR=/gcs/$B/$RUN TEST=/gcs/$B/test-v2" "mkdir -p /tmp/code/$RUN && cp \$ROOT_DIR/code/scripts/*.py /tmp/code/$RUN/ && cd /tmp/code/$RUN" "$CMD" > /tmp/$TASK
gcloud storage cp "/tmp/$TASK" "gs://$B/queue/$TASK" --quiet 2>/dev/null
echo "gs://$B/queue/$TASK"
