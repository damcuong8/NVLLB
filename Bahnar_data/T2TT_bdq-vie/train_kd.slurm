#!/bin/bash
#SBATCH --job-name=bdq
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=24
#SBATCH --mem=100G
#SBATCH --time=36:00:00
#SBATCH --output=/data2/cmdir/home/ioit107/dcuong/S2T/Bahnar_data/T2TT_bdq-vie/logs/%x-%j.out

set -euo pipefail

PROJECT_DIR="/data2/cmdir/home/ioit107/dcuong/S2T/Bahnar_data/T2TT_bdq-vie"
CONFIG_FILE="${PROJECT_DIR}/config_kd.json"
ACCEL_FILE="${PROJECT_DIR}/accelerate_config_single.yaml"
TRAIN_FILE="${PROJECT_DIR}/train_kd.py"

mkdir -p "${PROJECT_DIR}/logs"
cd "${PROJECT_DIR}"

source /data2/cmdir/home/ioit107/.conda/etc/profile.d/conda.sh
conda activate s2t

echo "=== Runtime Info ==="
echo "Host: $(hostname)"
echo "Workdir: $(pwd)"
echo "Python: $(which python)"
nvidia-smi || true

echo "=== Validate config_kd.json ==="
python -c "import json; json.load(open('${CONFIG_FILE}','r',encoding='utf-8')); print('config ok')"

echo "=== Start training ==="
export UNSLOTH_RETURN_LOGITS=1
accelerate launch \
  --config_file "${ACCEL_FILE}" \
  "${TRAIN_FILE}" \
  --config "${CONFIG_FILE}"
