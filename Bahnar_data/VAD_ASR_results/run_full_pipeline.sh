#!/usr/bin/env bash
# Pipeline đầy đủ: VAD+ASR (env omniasr) → Translate + Merge (env s2t)
# Chờ GPU rảnh trước khi chạy Phase 1.
#
# Usage:
#   bash run_full_pipeline.sh                          # dùng default DATE_TAG
#   bash run_full_pipeline.sh --date_tag 14_03_2026    # chỉ định ngày
#   bash run_full_pipeline.sh --skip_vad_asr           # bỏ qua Phase 1, chỉ Translate+Merge
#   bash run_full_pipeline.sh --skip_translate         # bỏ qua bước dịch, chỉ Merge
#   bash run_full_pipeline.sh --device cuda:1          # chọn GPU cụ thể

set -euo pipefail

# ───────────────────────── Config ─────────────────────────────────────────────
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="$(dirname "$SCRIPT_DIR")"   # …/Bahnar_data

CONDA_ASR="omniasr"   # env cho VAD+ASR
CONDA_S2T="s2t"       # env cho Translate + Merge

FREE_THRESHOLD_GB=10   # GB memory.used < ngưỡng này → coi GPU là "rảnh"
CHECK_INTERVAL_SEC=60  # giây kiểm tra lại nếu chưa có GPU rảnh

# ── Giá trị mặc định ──────────────────────────────────────────────────────────
DATE_TAG="yt_vtv5_14_03_2026"
DEVICE="cuda:0"              # rỗng = auto-detect (ghi đè bởi GPU rảnh tìm được)
SKIP_VAD_ASR=false
SKIP_TRANSLATE=false

BATCH_SIZE=16
MAX_DURATION=38.0
MIN_DURATION=2.0
SEGMENT_PAD_S=0.032

TRANSLATE_BATCH_SIZE=16
MAX_SEQ_LENGTH=32768

SILENCE_THRESHOLD=5.0
MAX_TOKENS=512
TOKENIZER="unsloth/Qwen3-4B"

# ── Parse tham số ─────────────────────────────────────────────────────────────
while [[ $# -gt 0 ]]; do
    case "$1" in
        --date_tag)          DATE_TAG="$2";               shift 2 ;;
        --device)            DEVICE="$2";                 shift 2 ;;
        --skip_vad_asr)      SKIP_VAD_ASR=true;           shift   ;;
        --skip_translate)    SKIP_TRANSLATE=true;          shift   ;;
        --batch_size)        BATCH_SIZE="$2";              shift 2 ;;
        --max_duration)      MAX_DURATION="$2";            shift 2 ;;
        --min_duration)      MIN_DURATION="$2";            shift 2 ;;
        --segment_pad_s)     SEGMENT_PAD_S="$2";           shift 2 ;;
        --translate_batch_size) TRANSLATE_BATCH_SIZE="$2"; shift 2 ;;
        --max_seq_length)    MAX_SEQ_LENGTH="$2";          shift 2 ;;
        --silence_threshold) SILENCE_THRESHOLD="$2";       shift 2 ;;
        --max_tokens)        MAX_TOKENS="$2";              shift 2 ;;
        --tokenizer)         TOKENIZER="$2";               shift 2 ;;
        *) echo "Unknown arg: $1"; exit 1 ;;
    esac
done

# ── Đường dẫn tự động theo DATE_TAG ──────────────────────────────────────────
INPUT_DIR="${BASE_DIR}/Raw_videos_data/bahnar_processed_${DATE_TAG}"
VAD_ASR_DIR="${BASE_DIR}/VAD_ASR_results/Master/vad_asr_output_${DATE_TAG}"
MODEL_DIR="${BASE_DIR}/T2TT_bdq-vie/bahnar_viet_t2t/checkpoint-4074"
MODEL_CACHE_DIR="${BASE_DIR}/T2TT_bdq-vie/model_cache"
OUTPUT_DIR="${BASE_DIR}/VAD_ASR_results/Translate/vad_asr_output_merged_silence${SILENCE_THRESHOLD}s_tokens${MAX_TOKENS}_${DATE_TAG}"

VAD_ASR_SCRIPT="${SCRIPT_DIR}/vad_asr_pipeline.py"
MERGE_SCRIPT="${SCRIPT_DIR}/vad_asr_merge_pipeline.py"

# ── Kích hoạt conda ────────────────────────────────────────────────────────────
CONDA_BASE="$(conda info --base)"
# shellcheck disable=SC1091
source "${CONDA_BASE}/etc/profile.d/conda.sh"

echo "============================================================"
echo "  run_full_pipeline.sh"
echo "  DATE_TAG         : ${DATE_TAG}"
echo "  INPUT_DIR        : ${INPUT_DIR}"
echo "  VAD_ASR_DIR      : ${VAD_ASR_DIR}"
echo "  OUTPUT_DIR       : ${OUTPUT_DIR}"
echo "  MODEL_DIR        : ${MODEL_DIR}"
echo "  MODEL_CACHE_DIR  : ${MODEL_CACHE_DIR}"
echo "  Env Phase 1 (ASR): ${CONDA_ASR}"
echo "  Env Phase 2 (S2T): ${CONDA_S2T}"
echo "  Skip VAD+ASR     : ${SKIP_VAD_ASR}"
echo "  Skip Translate   : ${SKIP_TRANSLATE}"
echo "============================================================"
echo ""

# ── Phase 1: VAD + ASR (env omniasr) ─────────────────────────────────────────
if [[ "$SKIP_VAD_ASR" == "true" ]]; then
    echo "⏭️  [Phase 1] Bỏ qua VAD+ASR (--skip_vad_asr)"
else
    echo "============================================================"
    echo "▶  PHASE 1: Chờ GPU rảnh (threshold < ${FREE_THRESHOLD_GB} GB)"
    echo "============================================================"

    FREE_THRESHOLD_MIB=$(( FREE_THRESHOLD_GB * 1024 ))
    free_gpu=""

    if [[ -n "$DEVICE" ]]; then
        # Người dùng đã chỉ định GPU cụ thể → dùng luôn
        free_gpu="${DEVICE//cuda:/}"
        echo "  GPU được chỉ định: cuda:${free_gpu}"
    else
        while true; do
            now=$(date '+%Y-%m-%d %H:%M:%S')
            gpu_info=$(nvidia-smi --query-gpu=index,memory.used --format=csv,noheader,nounits)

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
    fi

    echo "✅  GPU ${free_gpu} rảnh — chạy VAD+ASR (env: ${CONDA_ASR})..."
    echo ""

    conda activate "${CONDA_ASR}"

    CUDA_VISIBLE_DEVICES="${free_gpu}" python "${VAD_ASR_SCRIPT}" \
        --input_dir     "${INPUT_DIR}" \
        --output_dir    "${VAD_ASR_DIR}" \
        --batch_size    "${BATCH_SIZE}" \
        --max_duration  "${MAX_DURATION}" \
        --min_duration  "${MIN_DURATION}" \
        --segment_pad_s "${SEGMENT_PAD_S}" \
        --device        "cuda:0"   # CUDA_VISIBLE_DEVICES đã giới hạn GPU, dùng cuda:0

    conda deactivate
    echo ""
    echo "✅  Phase 1 hoàn tất."
fi

# ── Phase 2: Translate + Merge (env s2t) ─────────────────────────────────────
echo ""
echo "============================================================"
echo "▶  PHASE 2: Translate + Merge (env: ${CONDA_S2T})"
echo "============================================================"

conda activate "${CONDA_S2T}"

TRANSLATE_FLAG=""
[[ "$SKIP_TRANSLATE" == "true" ]] && TRANSLATE_FLAG="--skip_translate"

python "${MERGE_SCRIPT}" \
    --skip_vad_asr \
    --input_dir             "${INPUT_DIR}" \
    --vad_asr_dir           "${VAD_ASR_DIR}" \
    --output_dir            "${OUTPUT_DIR}" \
    --model_dir             "${MODEL_DIR}" \
    --model_cache_dir       "${MODEL_CACHE_DIR}" \
    --translate_batch_size  "${TRANSLATE_BATCH_SIZE}" \
    --max_seq_length        "${MAX_SEQ_LENGTH}" \
    --silence_threshold     "${SILENCE_THRESHOLD}" \
    --max_tokens            "${MAX_TOKENS}" \
    --tokenizer             "${TOKENIZER}" \
    ${TRANSLATE_FLAG}

conda deactivate

echo ""
echo "============================================================"
echo "🏁 PIPELINE HOÀN TẤT"
echo "   VAD+ASR CSV : ${VAD_ASR_DIR}"
echo "   Merged CSV  : ${OUTPUT_DIR}"
echo "============================================================"
