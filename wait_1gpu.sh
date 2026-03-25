#!/usr/bin/env bash
set -euo pipefail
THRESHOLD_MB=${THRESHOLD_MB:-10000}   # 15GB  
POLL_SEC=${POLL_SEC:-120} # 30 seconds
TRAIN_CMD=${*:-"CUDA_VISIBLE_DEVICES=1 python train_single.py"}

while true; do
  USED1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n '2p')
  echo "[INFO] GPU1=${USED1}MB (th=${THRESHOLD_MB}MB)"
  if (( USED1 < THRESHOLD_MB )); then
    echo "[OK] GPU1 rảnh → start train"

    exec bash -lc "$TRAIN_CMD"
  fi
  echo "[WAIT] kiểm tra lại sau ${POLL_SEC}s..."
  sleep "$POLL_SEC"
done
