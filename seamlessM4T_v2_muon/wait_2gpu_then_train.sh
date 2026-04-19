#!/usr/bin/env bash
set -euo pipefail
THRESHOLD_MB=${THRESHOLD_MB:-10000}   # 15GB  
POLL_SEC=${POLL_SEC:-120} # 30 seconds
TRAIN_CMD=${*:-"python -m torch.distributed.run --nproc_per_node=2 train_kaggle.py"}

while true; do
  USED0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n '1p')
  USED1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n '2p')
  echo "[INFO] GPU0=${USED0}MB, GPU1=${USED1}MB (th=${THRESHOLD_MB}MB)"
  if (( USED0 < THRESHOLD_MB )) && (( USED1 < THRESHOLD_MB )); then
    echo "[OK] cả 2 GPU rảnh → start train"
    export CUDA_VISIBLE_DEVICES="0,1"
    exec bash -lc "$TRAIN_CMD"
  fi
  echo "[WAIT] kiểm tra lại sau ${POLL_SEC}s..."
  sleep "$POLL_SEC"
done
