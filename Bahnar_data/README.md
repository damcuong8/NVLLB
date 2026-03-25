# Bahnar Data Pipeline

Pipeline gán nhãn bán tự động cho dữ liệu tiếng Bahnar (Speech-to-Text).

## Tổng quan workflow

```
┌─────────────────────────────────────────────────────────────────────────┐
│  PHASE 1: Thu thập & trích xuất                                         │
│                                                                         │
│  Raw_videos_data/run_all.py  (orchestrator)                             │
│  ├── crawl_bahnar.py  → Crawl video từ gialaitv.vn                      │
│  ├── process_bahnar.py                                                  │
│  │   ├── Tải video, tách audio (.m4a) bằng ffmpeg                       │
│  │   └── Trích subtitle images bằng VideoSubFinder (native Linux)       │
│  └── → Raw_videos_data/bahnar_processed_*/                              │
└──────────────┬──────────────────────────────┬───────────────────────────┘
               │                              │
               ▼                              ▼
┌──────────────────────────────────────┐   ┌──────────────────────────────┐
│  PHASE 2a: VAD + ASR + Dịch + Gộp    │   │  PHASE 2b: OCR subtitle      │
│                                      │   │                              │
│  vad_asr_merge_pipeline.py           │   │  batch_ocr_all_videos.py     │
│  (wrapper gọi 3 bước liên tiếp)      │   │  ├── Qwen3VL trên TXTImages  │
│                                      │   │  ├── Lọc dòng lỗi            │
│  ┌─ Bước 1: vad_asr_pipeline.py ──┐  │   │  └── Gộp dòng trùng (fuzzy)  │
│  │  ├── Silero VAD                │  │   │     → OCR_results/           │
│  │  ├── ASR (bdq_Latn)            │  │   └──────────────┬───────────────┘
│  │  └── → transcript Bahnar CSV   │  │                  │
│  └────────────────────────────────┘  │                  │
│                                      │                  │
│  ┌─ Bước 2: translate_transcript ──┐ │                  │
│  │  ├── T2TT model (checkpoint)    │ │                  │
│  │  └── → cột Translation trong CSV│ │                  │
│  └────────────────────────────────┘  │                  │
│                                      │                  │
│  ┌─ Bước 3: merge_vad_segments ───┐  │                  │
│  │  ├── Gộp đoạn silence ≤ 5s     │  │                  │
│  │  ├── Giới hạn ≤ 512 tokens     │  │                  │
│  │  └── Tokenizer: Qwen3-4B       │  │                  │
│  └────────────────────────────────┘  │                  │
│     → VAD_ASR_results/Translate/     │                  │
└──────────────┬───────────────────────┘                  │
               │                                          │
               ▼                                          ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PHASE 3: LLM Alignment (Vòng 1)                                        │
│                                                                         │
│  generate_prompts_batch.py                                              │
│  ├── Input: Translate/ (ASR + dịch gộp) + OCR_results/ (tiếng Việt)     │
│  ├── Tạo prompt cho LLM align OCR ↔ ASR timeline                        │
│  └── → Prompts_1/                                                       │
│                                                                         │
│  LLM alignment (thủ công qua web / run_batch_chunks.py)                 │
│  └── → Align_result_json/Temp_results/                                  │
│                                                                         │
│  backfill_bahnar_transcript.py                                          │
│  └── Điền bahnar_transcript từ ASR CSV vào JSON alignment               │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PHASE 4: Train T2TT model (Bahnar → Việt)                              │
│                                                                         │
│  T2TT_bdq-vie/                                                          │
│  ├── train.py: Unsloth + Qwen3-4B + LoRA                                │
│  ├── train_kd.py: Knowledge Distillation variant                        │
│  ├── dataset.py, dataloader.py: Dynamic bucket batching                 │
│  └── evaluator.py: BLEU, chrF++, COMET                                  │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PHASE 5: LLM Alignment (Vòng 2 - Master)                               │
│  Dịch ASR master bằng model ở trên                                                                       
│  generate_prompts_batch.py (với Master segments)                        │
│  └── → Prompts_2/                                                       │
│                                                                         │
│  LLM alignment → VAD_ASR_results/Master/                                │
│  (Kết quả cuối cùng, chất lượng cao hơn Vòng 1)                         │
└──────────────────────────────────┬──────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────┐
│  PHASE 6: Tạo training manifest                                         │
│                                                                         │
│  json_to_audio_csv.py            → Cắt audio + manifest CSV             │
│  remove_empty_translation_rows.py → Lọc dòng trống                      │
│  translate_viet_to_english_batch.py → Dịch Việt → Anh (Gemini)          │
│  merge_translations.py           → Gộp bản dịch Anh vào manifest        │
│                                                                         │
│  Output: audio_segments_20_01_2026_manifest_with_english.csv            │
│  Columns: Audio_path | bahnar_transcript | vietnamese | english         │
└─────────────────────────────────────────────────────────────────────────┘
```

## Cấu trúc thư mục

```
Bahnar_data/
│
├── 📁 Raw_videos_data/          # Video gốc, audio, subtitle images
│   ├── crawl_bahnar.py          # [Phase 1] Crawl video từ gialaitv.vn
│   ├── process_bahnar.py        # [Phase 1] Tải + tách audio + VideoSubFinder
│   └── run_all.py               # [Phase 1] Orchestrator (config tập trung)
├── 📁 VAD_ASR_results/          # VAD + ASR + Translate + Merge
│   ├── vad_asr_pipeline.py      # [Phase 2a] VAD + ASR → transcript CSV
│   ├── merge_vad_segments.py    # [Phase 2a] Gộp segment theo silence/token
│   ├── vad_asr_merge_pipeline.py # [Phase 2a] Wrapper chạy 3 bước liên tiếp
│   ├── Translate/               # Segments gộp (input cho alignment vòng 1)
│   └── Master/                  # Kết quả cuối (sau alignment vòng 2)
├── 📁 T2TT_bdq-vie/            # Training + inference pipeline Bahnar→Việt
│   └── translate_transcript.py  # [Phase 2a] Dịch Bahnar→Việt, thêm cột Translation
├── 📁 OCR_results/              # OCR subtitle tiếng Việt
├── 📁 Prompts_1/                # Prompts alignment vòng 1 (từ Translate/)
├── 📁 Prompts_2/                # Prompts alignment vòng 2 (từ Master/)
├── 📁 Align_result_json/        # Kết quả LLM alignment (JSON)
├── 📁 batch_results_*/          # Các round alignment khác nhau
├── 📁 audio_segments_*/         # Audio đã cắt theo segment
├── 📁 viet_to_en_*/             # Dịch Việt → Anh
├── 📁 VideoSubFinder_src/       # VideoSubFinder build từ source (Linux native)
│
├── backfill_bahnar_transcript.py # [Phase 3] Điền Bahnar vào alignment JSON
├── generate_prompts_batch.py    # [Phase 3,5] Tạo prompt cho LLM alignment
├── run_batch_chunks.py          # [Phase 3] Gọi LLM API (hiện dùng web thủ công)
├── json_to_audio_csv.py         # [Phase 6] Cắt audio → manifest
├── remove_empty_translation_rows.py  # [Phase 6] Lọc manifest
├── translate_viet_to_english_batch.py # [Phase 6] Việt → Anh
├── merge_translations.py        # [Phase 6] Gộp bản dịch Anh
├── check_translation_ratio.py   # QA: kiểm tra tỉ lệ dịch
├── check_translation_errors.py  # QA: kiểm tra lỗi dịch
├── generate_prompts_eng_vie.py  # Tạo prompt Việt→Anh
├── generate_prompts_for_finetune.py # Tạo prompt cho finetune
└── pre_processing_data_text_viba.ipynb # Notebook xử lý text
```

## Trạng thái hiện tại

Pipeline đã hoàn thành cơ bản. Một số điểm cần lưu ý:

- **run_batch_chunks.py**: Import `run_batch_job` (file không tồn tại). Hiện alignment được thực hiện thủ công qua web LLM.
- **OCR_Vie_clean_recleaned/**: Output từ pipeline cũ (Kaggle), vẫn đang dùng nhưng chưa cập nhật script.
- **batch_results_\*/**: Mỗi folder là một round alignment khác nhau qua các lần thử nghiệm.
- **kaggle_output/**: Pipeline ban đầu chạy trên Kaggle, sau chuyển sang local.
- Các bước còn lẻ tẻ, chưa hoàn toàn tự động end-to-end.

## Dependencies

- Python 3.10+
- PyTorch, torchaudio
- transformers, unsloth, trl, peft
- chandra (Qwen3VL wrapper)
- rapidfuzz
- google-genai (Vertex AI / Gemini)
- ffmpeg
- VideoSubFinder CLI build từ source (Linux native, CUDA-enabled)
- sacrebleu, comet (evaluation)

## Environment variables

| File | Key | Mục đích |
|------|-----|----------|
| `.env` | `GOOGLE_API_KEY` | Gemini API cho dịch thuật |
| `T2TT_bdq-vie/.env` | `WANDB_API_KEY` | Weights & Biases logging |
