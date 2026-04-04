#!/usr/bin/env bash
set -euo pipefail
THRESHOLD_MB=${THRESHOLD_MB:-10000}   # 10GB default
POLL_SEC=${POLL_SEC:-60} # 60 seconds default

# Kiểm tra số lượng GPU có sẵn
NUM_GPUS=$(nvidia-smi --list-gpus | wc -l)
echo "[INFO] Phát hiện ${NUM_GPUS} GPU(s)"

# Xác định lệnh train cho multi-GPU và single-GPU
MULTI_GPU_CMD="accelerate launch --config_file accelerate_config.yaml train.py --config config.json"
SINGLE_GPU_CMD="accelerate launch --config_file accelerate_config_single.yaml train.py --config config_kd.json"

# Sử dụng lệnh từ tham số nếu có, nếu không dùng mặc định
if [ $# -gt 0 ]; then
  TRAIN_CMD="$*"
else
  # Sẽ được set trong loop dựa trên GPU available
  TRAIN_CMD=""
fi

echo "[INFO] Threshold: ${THRESHOLD_MB}MB, Poll interval: ${POLL_SEC}s"

while true; do
  USED0=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n '1p')
  
  if [ "$NUM_GPUS" -ge 2 ]; then
    # Có 2+ GPU: ưu tiên chạy 2 GPU, fallback về 1 GPU
    USED1=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | sed -n '2p')
    echo "[INFO] GPU0=${USED0}MB, GPU1=${USED1}MB (th=${THRESHOLD_MB}MB)"
    
    if (( USED0 < THRESHOLD_MB )) && (( USED1 < THRESHOLD_MB )); then
      # Cả 2 GPU rảnh → chạy với 2 GPU
      echo "[OK] Cả 2 GPU rảnh → start train với 2 GPU"
      export CUDA_VISIBLE_DEVICES="0,1"
      CMD_TO_RUN=${TRAIN_CMD:-"$MULTI_GPU_CMD"}
      exec bash -lc "$CMD_TO_RUN"
    elif (( USED0 < THRESHOLD_MB )); then
      # Chỉ GPU0 rảnh → chạy với 1 GPU
      echo "[OK] GPU0 rảnh (GPU1 bận) → start train với 1 GPU"
      export CUDA_VISIBLE_DEVICES="0"
      CMD_TO_RUN=${TRAIN_CMD:-"$SINGLE_GPU_CMD"}
      exec bash -lc "$CMD_TO_RUN"
    elif (( USED1 < THRESHOLD_MB )); then
      # Chỉ GPU1 rảnh → chạy với 1 GPU
      echo "[OK] GPU1 rảnh (GPU0 bận) → start train với 1 GPU"
      export CUDA_VISIBLE_DEVICES="1"
      CMD_TO_RUN=${TRAIN_CMD:-"$SINGLE_GPU_CMD"}
      exec bash -lc "$CMD_TO_RUN"
    else
      # Cả 2 GPU đều bận
      echo "[WAIT] Cả 2 GPU đều bận, kiểm tra lại sau ${POLL_SEC}s..."
    fi
  else
    # Chỉ có 1 GPU
    echo "[INFO] GPU0=${USED0}MB (th=${THRESHOLD_MB}MB)"
    
    if (( USED0 < THRESHOLD_MB )); then
      echo "[OK] GPU0 rảnh → start train với 1 GPU"
      export CUDA_VISIBLE_DEVICES="0"
      CMD_TO_RUN=${TRAIN_CMD:-"$SINGLE_GPU_CMD"}
      exec bash -lc "$CMD_TO_RUN"
    else
      echo "[WAIT] GPU đang bận, kiểm tra lại sau ${POLL_SEC}s..."
    fi
  fi
  
  sleep "$POLL_SEC"
done
