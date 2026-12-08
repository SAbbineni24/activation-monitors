#!/bin/bash
# The GPU steps of the second and third rounds. The README says when to run each. Finished steps are skipped.
# Usage: scripts/gpu.sh rewrite | round2 | round3
set -euo pipefail
cd "$(dirname "$0")"
ROOT=${ROOT_DIR:-$(cd .. && pwd)}
D=$ROOT/data R=$ROOT/results N=$D/v2/neurons.json

activations() {  # <round> <neurons>: what the probes read, for that round's training and development prompts
  for s in train dev; do python3 v2_extract.py --prompts "$D/$1/$s.parquet" --neurons "$2" --out "$D/$1/features/$s"; done
  python3 v2_guard.py "$D/$1/dev.parquet" "$D/$1/features/dev_guard.parquet"
}

test_set() {  # <prompts> <folder>: the same for a test, with the guard's outputs
  python3 v2_extract.py --prompts "$D/$1" --neurons "$N" --out "$D/$2/features"
  python3 v2_guard.py "$D/$1" "$D/$2/guard.parquet"
}

case ${1:-} in
rewrite)
  [ -e "$D/rewrites.parquet" ] || python3 rewrite.py
  ;;
round2)
  python3 v2_label.py
  [ -e "$N" ] || python3 v2_extract.py --prompts "$D/v2/train.parquet" --pick "$D/v2/labels.parquet" --frozen "$D/v2/frozen32.json" --neurons "$N"
  activations v2 "$N"
  [ -e "$R/probe_v2/weights.npz" ] || python3 v2_train.py --data "$D/v2" --features "$D/v2/features" --out "$R/probe_v2"
  ;;
round3)
  python3 v2_label.py --prompts "$D/v3/train.parquet" --out "$D/v3/labels.parquet"
  activations v3 "$D/v3/neurons32.json"
  [ -e "$R/probe_v3/weights.npz" ] || python3 v3_train.py
  test_set test_v3/prompts.parquet test_v3
  test_set test_v2/prompts.parquet test_v2
  test_set holdout/prompts.parquet holdout_v2
  ;;
*) echo "Usage: scripts/gpu.sh rewrite | round2 | round3"; exit 1 ;;
esac
