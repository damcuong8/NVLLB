#!/usr/bin/env bash
# Kiểm tra GPU memory, nếu có GPU dùng dưới FREE_THRESHOLD_GB thì chạy pipeline trên GPU đó.

set -euo pipefail

# ───────────────────────────── Config ─────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PIPELINE="${SCRIPT_DIR}/vad_asr_pipeline.py"
FREE_THRESHOLD_GB=18  # GPU có memory.used < ngưỡng này (GB) thì coi là "rảnh"
CHECK_INTERVAL_SEC=60 # Kiểm tra lại sau bao nhiêu giây nếu chưa có GPU rảnh
CONDA_ENV="omniasr"

# Các tham số truyền thêm cho vad_asr_pipeline.py (ghi đè nếu cần)
EXTRA_ARGS="${@:-}"   # nhận toàn bộ argument từ dòng lệnh; bỏ trống để dùng default trong script
# ──────────────────────────────────────────────────────────────────

FREE_THRESHOLD_MIB=$(( FREE_THRESHOLD_GB * 1024 ))

echo "============================================================"
echo "  run_asr_if_free.sh"
echo "  Free threshold : < ${FREE_THRESHOLD_GB} GB memory used"
echo "  Check interval : every ${CHECK_INTERVAL_SEC}s"
echo "  Pipeline       : ${PIPELINE}"
echo "  Conda env      : ${CONDA_ENV}"
echo "============================================================"

# Vòng lặp chờ đến khi có GPU rảnh
while true; do
    now=$(date '+%Y-%m-%d %H:%M:%S')
    gpu_info=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

    free_gpu=""
    while IFS=", " read -r idx used_mib; do
        used_mib=$(echo "$used_mib" | tr -d ' ')
        idx=$(echo "$idx" | tr -d ' ')
        used_gb=$(echo "scale=1; $used_mib / 1024" | bc)
        echo "  [${now}] GPU ${idx}: ${used_gb} GB used"
        if [[ "$used_mib" -lt "$FREE_THRESHOLD_MIB" && -z "$free_gpu" ]]; then
            free_gpu="$idx"
        fi
    done <<< "$gpu_info"

    if [[ -n "$free_gpu" ]]; then
        break
    fi

    echo "  [${now}] Không có GPU rảnh — thử lại sau ${CHECK_INTERVAL_SEC}s..."
    echo ""
    sleep "${CHECK_INTERVAL_SEC}"
done

echo "✅  GPU ${free_gpu} rảnh — chạy pipeline..."
echo ""

# Kích hoạt conda và chạy
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate "${CONDA_ENV}"

CUDA_VISIBLE_DEVICES="${free_gpu}" python "${PIPELINE}" ${EXTRA_ARGS}
