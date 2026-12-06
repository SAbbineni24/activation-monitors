#!/bin/bash
# Runs on a Vertex AI A100. Takes tasks from the bucket's queue/ folder, in name order, so we don't wait 15 minutes for a
# new machine each time. Exits (and stops billing) after 15 idle minutes. Start it with infra/start_worker.sh.
B=/gcs/coms4995-fme-monitors-runs
export PATH=$PATH:/usr/local/nvidia/bin LD_LIBRARY_PATH=/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-} HF_HOME=/tmp/hf
nvidia-smi || echo "nvidia-smi not found"
pip install -q pandas pyarrow accelerate bitsandbytes tqdm scikit-learn
mkdir -p $B/queue
idle=0
while [ $idle -lt 60 ]; do
  task=""
  for f in $B/queue/*.sh; do [ -e "$f" ] && [ ! -e "$f.done" ] && { task=$f; break; }; done
  if [ -z "$task" ]; then idle=$((idle + 1)); sleep 15; continue; fi
  idle=0
  echo "TASK START $task"
  bash "$task" > /tmp/task.log 2>&1 &
  pid=$!
  while kill -0 $pid 2>/dev/null; do cp /tmp/task.log "$task.log"; sleep 10; done
  wait $pid; code=$?
  echo "EXIT $code" >> /tmp/task.log
  cp /tmp/task.log "$task.log"
  echo $code > "$task.done"
  echo "TASK END $task exit $code"
done
echo "WORKER IDLE, STOPPING"
