# Bahnar Data Pipeline

Pipeline gán nhãn bán tự động cho dữ liệu tiếng Bahnar (Speech-to-Text, dịch Bahnar→Việt, căn chỉnh với phụ đề OCR, và chuẩn bị manifest huấn luyện).

Chi tiết theo từng thư mục: [Raw_videos_data/README.md](Raw_videos_data/README.md), [VAD_ASR_results/README.md](VAD_ASR_results/README.md), [OCR_results/README.md](OCR_results/README.md).

📊 **Sơ đồ pipeline chi tiết (có mermaid diagram)**: [PIPELINE.md](PIPELINE.md)

## Tổng quan workflow

```
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 1: Thu thập & trích xuất (Raw_videos_data/)                          │
│  • gialaitv: pipeline_gialaitv.py (orchestrator) → crawl_bahnar.py, process_bahnar.py │
│  • YouTube: crawl_playlist_yt.py, download_and_process_playlist.py          │
│  → bahnar_processed_<tag>/  (audio .flac + subtitle_images/ TXT/RGB)        │
└───────────────────────────────┬───────────────────────────────┬───────────────┘
                                │                               │
                                ▼                               ▼
┌───────────────────────────────┴───┐   ┌───────────────────────────────────────┐
│  PHASE 2a: VAD + ASR + dịch + gộp│   │  PHASE 2b: OCR phụ đề Việt           │
│  (VAD_ASR_results/)               │   │  (OCR_results/)                       │
│                                   │   │  batch_ocr_all_videos.py (Qwen3VL)    │
│  vad_asr_pipeline.py              │   │  → OCR_Vie_txt_<tag>/*.csv           │
│  • Silero VAD, ASR omniASR_LLM_7B  │   └───────────────────────────────────────┘
│  • Chia segment: max_duration,     │
│    min_duration, max_silence       │
│  • Resume: vad_asr_progress.json   │
│                                   │
│  T2TT_bdq-vie/translate_transcript│
│  → cột Translation               │
│                                   │
│  merge_vad_segments.py (silence + │
│  token limit, Qwen tokenizer)    │
│                                   │
│  Hoặc một lệnh:                   │
│  vad_asr_merge_pipeline.py       │
│  Hoặc shell: run_full_pipeline.sh │
│  → Master/vad_asr_output_<tag>/    │
│  → Translate/...merged_..._<tag>/  │
└───────────────────┬───────────────┘
                    │
                    ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 3: LLM alignment — vòng 1 (Translate / segment gộp)                  │
│   generate_prompts_first_align.py           │
│  Input: VAD_ASR_results/Translate/ + OCR_results/                           │
│  → Prompts_Translate/ hoặc Prompts_<type>/                                   │
│  → Align_result_json/... (JSON rỗng stub + kết quả sau khi chạy LLM)        │
│                                                                              │
│  Gọi LLM: thủ công / web, hoặc Vertex batch: gemini_align_call.py           │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 4: Huấn luyện T2TT (Bahnar → Việt) — T2TT_bdq-vie/                   │
│  train.py, train_kd.py, dataset.py, dataloader.py, evaluator.py              │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 5: Vòng 2 — Master (segment chi tiết + dịch model mới)               │
│  phase4_phase5_pipeline.py: train → inference Master CSV →                  │
│    generate_prompts_final_align.py (type=Master)                            │
│  → Prompts_Master/..., Align_result_json/Master_results/...                  │
│  (Tùy chọn lại gemini_align_call.py cho batch)                              │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
                                   ▼
┌─────────────────────────────────────────────────────────────────────────────┐
│  PHASE 6: Manifest + Việt → Anh (cuối pipeline dữ liệu)                     │
│  run_backfill_to_prompts.py — gộp 3 bước:                                   │
│    1) Backfill Translation từ JSON align Master → CSV Master                │
│    2) Cắt audio + train_<tag>.csv                                           │
│    3) Prompt TXT Việt→Anh + JSON stub                                        │
│  Công cụ tách (config trong file): json_to_audio_csv.py, merge_translations.py│
│  → final_dataset/, viet_to_en_prompts/, viet_to_en_jsons/                    │
└─────────────────────────────────────────────────────────────────────────────┘
```

## Cấu trúc thư mục (repo)

```
Bahnar_data/
├── Raw_videos_data/           # Phase 1 — xem README trong thư mục
├── VAD_ASR_results/           # Phase 2a — VAD/ASR/merge + README
├── OCR_results/               # Phase 2b — OCR + README
├── T2TT_bdq-vie/              # Train + inference dịch; translate_transcript.py
│
├── Prompts_*/                 # Prompt alignment (tên folder theo batch/script)
├── Prompts_Master/            # Prompt vòng 2 (generate_prompts_final_align)
├── Align_result_json/         # Kết quả căn chỉnh (Translate_results/, Master_results/, …)
├── final_dataset/             # Audio cắt + manifest CSV (train_<tag>.csv)
├── viet_to_en_prompts/        # Prompt dịch Việt → Anh
├── viet_to_en_jsons/          # JSON kết quả / stub dịch Anh
├── vi_en_error_prompts/       # Prompt lỗi dịch Việt → Anh (retry)
├── VideoSubFinder_src/        # Source code build VideoSubFinder (Linux)
│
├── generate_prompts_batch.py  # Prompt alignment (CLI/date_tag)
├── generate_prompts_first_align.py   # Biến thể cấu hình cứng cho vòng 1
├── generate_prompts_final_align.py   # Vòng 2 / Master
├── gemini_align_call.py       # Vertex AI batch Gemini → JSON align
├── phase4_phase5_pipeline.py  # Train T2TT + inference Master + prompt Master
├── run_backfill_to_prompts.py # Phase 6: backfill CSV + cắt audio + prompt Việt→Anh
├── run_vi_en_full_pipeline.py # Pipeline đầy đủ dịch Việt → Anh (batch Gemini)
├── json_to_audio_csv.py       # Cắt segment + manifest (config trong file)
├── merge_translations.py      # Gộp bản dịch Anh từ JSON vào CSV manifest
├── translation_qa.py          # QA dịch trên CSV
├── generate_prompts_eng_vie.py
└── …
```

## Script gốc theo phase

| Phase | Vị trí / script | Ghi chú |
|-------|------------------|---------|
| 1 | `Raw_videos_data/run_all.py`, `process_bahnar.py`, `crawl_bahnar.py` | State trong `State_crawl_videos/` |
| 1 | `Raw_videos_data/crawl_playlist_yt.py`, `download_and_process_playlist.py` | YouTube + process |
| 2a | `VAD_ASR_results/vad_asr_pipeline.py` | `--max_silence` chia thêm khi silence giữa speech quá dài |
| 2a | `VAD_ASR_results/run_full_pipeline.sh`, `run_asr_if_free.sh` | Env `omniasr` / chờ GPU |
| 2a | `VAD_ASR_results/vad_asr_merge_pipeline.py` | VAD+ASR + translate + merge, resume theo phase |
| 2b | `OCR_results/batch_ocr_all_videos.py` | Đọc `TXTImages/` |
| 3–5 | `generate_prompts_*.py`, `gemini_align_call.py` | Tên file CSV: batch mới thường `*.csv`;
| 4–5 | `phase4_phase5_pipeline.py` | Gọi `train.py` + `translate_transcript` + `generate_prompts_final_align.py` |
| 6 | `run_backfill_to_prompts.py` | Đường dẫn chuẩn trong script: `Align_result_json/Master_results/align_<tag>` |
| QA | `translation_qa.py` | Báo cáo trên CSV có `Translation` |
| Dịch lại CSV | `VAD_ASR_results/backfill_translate.py` | Không nhầm với backfill JSON → CSV của `run_backfill_to_prompts.py` |


## Dependencies (tóm tắt)

- Python 3.10+
- PyTorch, torchaudio; `transformers`, Unsloth/TRL/PEFT (train T2TT)
- VAD/ASR: Silero, `omnilingual_asr` (env thực tế thường tách, ví dụ `omniasr`)
- OCR: `chandra` (Qwen3VL), `rapidfuzz`
- Cloud: `google-genai`, GCS (Vertex batch — `gemini_align_call.py`)
- Hệ thống: `ffmpeg`, VideoSubFinder (build trong `VideoSubFinder_src/`)
- Đánh giá: sacrebleu, COMET (trong `T2TT_bdq-vie/`)

## Biến môi trường

| Vị trí | Biến | Mục đích |
|--------|------|----------|
| `.env` (repo gốc) | `GOOGLE_API_KEY` hoặc tương đương | Gemini / API tùy script |
| Vertex batch | `GOOGLE_CLOUD_PROJECT`, `GOOGLE_CLOUD_LOCATION`, `GOOGLE_APPLICATION_CREDENTIALS` | `gemini_align_call.py` |
| `T2TT_bdq-vie/.env` | `WANDB_API_KEY` | Logging huấn luyện (nếu bật) |
