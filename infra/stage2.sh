#!/bin/bash
# Vertex AI job: rewrites, Qwen3-8B activations, guard scores, text classifier, and the judge on validation. Finished steps are skipped, so a preempted
# spot job can simply be resubmitted. Usage: stage2.sh <bucket folder> [extra args for a pilot]
set -euo pipefail
export ROOT_DIR=$1 HF_HOME=/tmp/hf LIMIT_REWRITE=${2:-} LIMIT=${3:-}
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
pip install -q pandas pyarrow accelerate bitsandbytes tqdm scikit-learn
mkdir -p /tmp/code && cp -r "$ROOT_DIR"/code/scripts /tmp/code/ && cd /tmp/code/scripts
python -c "import torch, transformers, vllm; print('VERSIONS', torch.__version__, transformers.__version__, vllm.__version__)"
[ -f "$ROOT_DIR/data/rewrites.parquet" ] || python rewrite.py ${LIMIT_REWRITE:+--limit $LIMIT_REWRITE}
[ -f "$ROOT_DIR/data/activations/layers.json" ] || python extract.py --batch 64 ${LIMIT:+--limit $LIMIT}
[ -f "$ROOT_DIR/results/guard_0.6B.parquet" ] || python guard.py --size 0.6B --batch 64 ${LIMIT:+--limit $LIMIT}
[ -f "$ROOT_DIR/results/guard_4B.parquet" ] || python guard.py --size 4B --batch 32 ${LIMIT:+--limit $LIMIT}
[ -f "$ROOT_DIR/results/text_classifier.parquet" ] || python text_classifier.py ${LIMIT:+--limit $LIMIT}
[ -f "$ROOT_DIR/results/judge_dev.parquet" ] || [ -n "$LIMIT" ] || python judge.py --dev
echo STAGE2 DONE
