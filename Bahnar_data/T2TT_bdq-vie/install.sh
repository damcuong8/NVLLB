#!/usr/bin/env bash
# Cài đúng thứ tự để giữ torch==2.9.0 (flash-attn compatible)
set -e

# 1) torch trước, pin chặt
pip install torch==2.9.0 torchvision==0.24.0 torchaudio==2.9.0 \
    --index-url https://download.pytorch.org/whl/cu128

# 2) flash-attn (wheel khớp torch2.9 + cu128 + cp312)
pip install "flash-attn==2.8.3" --no-build-isolation

# 3) unsloth KHÔNG cho nó kéo torch lên (--no-deps)
pip install unsloth --no-deps
# Cài các dep của unsloth (ngoại trừ torch) theo thứ tự bình thường
pip install unsloth_zoo transformers trl peft accelerate bitsandbytes \
    xformers cut_cross_entropy

# 4) Các gói còn lại
pip install \
    pandas numpy tqdm sacrebleu \
    sentencepiece protobuf packaging \
    huggingface_hub datasets wandb

# 5) Kiểm tra
python - << 'PY'
import torch
print("torch:", torch.__version__, "cuda:", torch.version.cuda)
try:
    from flash_attn import flash_attn_qkvpacked_func
    print("flash-attn: OK")
except Exception as e:
    print("flash-attn import error:", e)
try:
    import unsloth
    print("unsloth: OK")
except Exception as e:
    print("unsloth import error:", e)
import accelerate
print("accelerate:", accelerate.__version__)
PY
