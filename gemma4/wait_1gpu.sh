#!/usr/bin/env bash
set -euo pipefail
THRESHOLD_MB=${THRESHOLD_MB:-10000}   # 15GB  
POLL_SEC=${POLL_SEC:-120} # 30 seconds
GPU_INDEX=${GPU_INDEX:-0}
GPU_ROW=$((GPU_INDEX + 1))
TRAIN_CMD=${*:-"CUDA_VISIBLE_DEVICES=${GPU_INDEX} python train_full_encoder.py --config config.yaml"}

while true; do
  USED_MB=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n "${GPU_ROW}p")
  echo "[INFO] GPU${GPU_INDEX}=${USED_MB}MB (th=${THRESHOLD_MB}MB)"
  if (( USED_MB < THRESHOLD_MB )); then
    echo "[OK] GPU${GPU_INDEX} rảnh → start train"

    exec bash -lc "$TRAIN_CMD"
  fi
  echo "[WAIT] kiểm tra lại sau ${POLL_SEC}s..."
  sleep "$POLL_SEC"
done
