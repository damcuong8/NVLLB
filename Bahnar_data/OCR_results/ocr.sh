#!/usr/bin/env bash

set -euo pipefail

# Configuration
# Delay before first GPU check (seconds)
# If you want the original behavior of "2 hours", set this to 7200.
DELAY_SECONDS=0
GPU_INDEX=1
MEMORY_THRESHOLD_MIB=40000       # < 20 GiB ~= 20000 MiB
CHECK_INTERVAL_SECONDS=60
TARGET_SCRIPT="/home/uet/cuongdam/S2T/Bahnar_data/OCR_results/batch_ocr_all_videos.py"
LOG_FILE="/home/uet/cuongdam/S2T/Bahnar_data/OCR_results/ocr.log"

timestamp() {
  date "+%Y-%m-%d %H:%M:%S"
}

echo "[$(timestamp)] Started scheduler. Waiting 2 hours before first GPU check..." | tee -a "$LOG_FILE"
sleep "$DELAY_SECONDS"

while true; do
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    echo "[$(timestamp)] ERROR: nvidia-smi not found. Exiting." | tee -a "$LOG_FILE"
    exit 1
  fi

  used_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$GPU_INDEX" 2>/dev/null | tr -d '[:space:]' || true)"

  if [[ -z "${used_mib}" || ! "${used_mib}" =~ ^[0-9]+$ ]]; then
    echo "[$(timestamp)] Could not read GPU ${GPU_INDEX} memory usage. Retry in ${CHECK_INTERVAL_SECONDS}s..." | tee -a "$LOG_FILE"
    sleep "$CHECK_INTERVAL_SECONDS"
    continue
  fi

  if (( used_mib < MEMORY_THRESHOLD_MIB )); then
    echo "[$(timestamp)] GPU ${GPU_INDEX} memory used: ${used_mib} MiB (< ${MEMORY_THRESHOLD_MIB} MiB). Running OCR..." | tee -a "$LOG_FILE"
    # Force the OCR process to only see the selected GPU.
    export CUDA_VISIBLE_DEVICES="${GPU_INDEX}"
    echo "[$(timestamp)] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (forcing torch device cuda:0 inside the process)" | tee -a "$LOG_FILE"
    python3 "$TARGET_SCRIPT" --device "cuda:0" >> "$LOG_FILE" 2>&1
    exit_code=$?
    echo "[$(timestamp)] OCR script finished with exit code: ${exit_code}" | tee -a "$LOG_FILE"
    exit "$exit_code"
  fi

  echo "[$(timestamp)] GPU ${GPU_INDEX} memory used: ${used_mib} MiB (>= ${MEMORY_THRESHOLD_MIB} MiB). Retry in ${CHECK_INTERVAL_SECONDS}s..." | tee -a "$LOG_FILE"
  sleep "$CHECK_INTERVAL_SECONDS"
done
