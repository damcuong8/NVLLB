# T2TT_bdq-vie/

Pipeline training và inference cho model dịch **Bahnar → Tiếng Việt** (Text-to-Text Translation).

## Kiến trúc model

- **Base model**: `unsloth/Qwen3-4B`
- **Fine-tuning**: LoRA (r=64, alpha=128, dropout=0.05)
- **Target modules**: q_proj, k_proj, v_proj, o_proj, gate_proj, up_proj, down_proj
- **Max sequence length**: 32768
- **Framework**: Unsloth + HuggingFace TRL (SFTTrainer)

## Cấu trúc

```
T2TT_bdq-vie/
│
├── train.py                    # Training chính (Unsloth + LoRA)
├── train_kd.py                 # Training với Knowledge Distillation (HuggingFace)
├── dataset.py                  # BidirectionalDataset + QwenChatCollator
├── dataloader.py               # DynamicBucketBatchSampler (batch theo token count)
├── evaluator.py                # Evaluation: BLEU, chrF++, COMET
├── inference.py                # BahnarVietnameseInference class
├── train_callback.py           # MTMetricsCallback (eval during training)
├── translate_transcript.py     # Batch dịch ASR CSV files
├── create_val_test_csv.py      # Tạo val.csv, test.csv từ parallel text
├── analyze_token_stats.py      # Thống kê token length
│
├── config.json                 # Config training chuẩn
├── config_kd.json              # Config Knowledge Distillation
├── config_embed.json           # Config train full embedding
│
├── bahnarvie_text/             # Parallel text files (ba/vi/en)
├── bahnar_viet_t2t/            # Checkpoint đã train
│   └── checkpoint-6430/
├── bahnar_viet_t2t_kd/         # Checkpoint KD
├── evaluation_ba2vi/           # Kết quả eval ba→vi
├── evaluation_en2vi/           # Kết quả eval en→vi
├── evaluation_vi2en/           # Kết quả eval vi→en
├── vad_asr_output/             # Output inference mẫu
├── wandb/                      # Training logs
└── unsloth_compiled_cache/     # Cache compiled model
```

## Scripts chi tiết

### train.py

Training chính với Unsloth. Hỗ trợ:
- Standard SFTTrainer
- Knowledge Distillation (`KDSFTTrainer`): KD loss = KL divergence sau token `</think>` (id 151668)
- Dynamic bucket batching (`KDBucketSFTTrainer`): batch theo tổng token, multiple of 8

```bash
python train.py --config config.json
python train.py --config config.json --resume-from-checkpoint
```

### train_kd.py

Variant dùng HuggingFace thuần (không Unsloth). Cùng logic KD nhưng dùng `AutoModelForCausalLM + PEFT`.

### dataset.py

- `BidirectionalDataset`: Đọc CSV với columns `Tiếng Bahnar`, `Tiếng Việt`, (optional `Tiếng Anh`)
- Hướng dịch: `ba2vi` only
- Chat template: system prompt + user instruction
- Optional thinking mode (`enable_thinking`)
- `QwenChatCollator`: Pad, mask prompt positions với -100

### inference.py

```python
from inference import BahnarVietnameseInference
translator = BahnarVietnameseInference("path/to/checkpoint")
result = translator.translate("bahnar text here")
```

### translate_transcript.py

Batch dịch tất cả CSV trong folder ASR output. Thêm column `Translation` vào CSV gốc.

**Input mặc định**: `VAD_ASR_results/vad_asr_output_03_03_2026/`

### evaluator.py

```python
from evaluator import MedicalMTEvaluator
evaluator = MedicalMTEvaluator("path/to/checkpoint")
evaluator.evaluate_full_pipeline("test.csv", "output_dir/")
# Output: predictions.json, metrics.json, bleu_scores.json
```

Metrics: BLEU (sacrebleu), chrF++, COMET (optional)

## Dataset format

CSV với columns:

| Column | Mô tả | Bắt buộc |
|--------|-------|----------|
| `Tiếng Bahnar` | Source text | Có |
| `Tiếng Việt` | Target text | Có |
| `Tiếng Anh` | Teacher text (cho KD) | Không |

## Configs

| Config | KD | Batch strategy | Ghi chú |
|--------|-----|---------------|---------|
| `config.json` | Off | Standard | Training chuẩn |
| `config_kd.json` | On (alpha=1.0, temp=1.0) | Dynamic bucket | Teacher: Qwen3-4B |
| `config_embed.json` | — | — | `train_full_embed_tokens: true` |

## Vai trò trong pipeline

1. **Nhận training data** từ `Align_result_json/` (chuyển JSON → CSV)
2. **Train model** Bahnar → Việt
3. **Inference** trên ASR output → thêm `Translation` column
4. Kết quả inference được dùng cho alignment vòng 2 (`Master/` → `Prompts_2/`)
5. Lặp lại: alignment tốt hơn → training data tốt hơn → model tốt hơn

## Lưu ý

- Checkpoint `bahnar_viet_t2t/checkpoint-6430/` và `wandb/` chiếm ~2.1GB. **Không nên đưa vào Git.**
- `unsloth_compiled_cache/` là cache, có thể xóa và tái tạo.
- `.env` chứa `WANDB_API_KEY` — **không commit**.
