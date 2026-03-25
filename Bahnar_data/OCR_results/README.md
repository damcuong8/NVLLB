# OCR_results/

OCR subtitle tiếng Việt từ ảnh subtitle đã trích bởi VideoSubFinder.

## Cấu trúc

```
OCR_results/
├── batch_ocr_all_videos.py           # Script chạy OCR + cleaning
├── OCR_Vie_txt_07_02_2026/           # Output OCR batch 07/02/2026
│   └── <video_name>.csv
├── OCR_Vie_txt_03_03_2026/           # Output OCR batch 03/03/2026
│   └── <video_name>.csv
└── OCR_Vie_clean_recleaned/          # Output OCR từ pipeline cũ (Kaggle)
    └── <video_name>_cleaned.csv
```

## batch_ocr_all_videos.py

**Input:** `Raw_videos_data/bahnar_processed_*//<video>/subtitle_images/TXTImages/`

**Output:** `OCR_Vie_txt_*/<video>.csv`

**Quy trình:**
1. Load model Qwen3VL (qua thư viện `chandra`)
2. OCR từng ảnh subtitle → text tiếng Việt
3. **Cleaning tự động:**
   - Loại dòng < 3 ký tự chữ cái
   - Loại dòng toàn chữ hoa không có chữ thường
   - Loại nội dung HTML/math
   - Gộp dòng trùng lặp liên tiếp (rapidfuzz ≥ 85% similarity)

## Format dữ liệu

### OCR_Vie_txt_* (format hiện tại)

| Column | Mô tả |
|--------|-------|
| `file` | Đường dẫn ảnh (chứa timestamp trong tên file) |
| `text` | Text đã parse (thường trống) |
| `raw_markdown` | Output gốc từ model (nguồn text chính) |
| `error` | Thông báo lỗi nếu OCR thất bại |

Timestamp được parse từ tên file: `{h}_{mm}_{ss}_{ms}__{h}_{mm}_{ss}_{ms}_{hash}.ext`

### OCR_Vie_clean_recleaned/ (format cũ - Kaggle)

| Column | Mô tả |
|--------|-------|
| `text` | Text tiếng Việt |
| `start` | Thời gian bắt đầu (milliseconds) |
| `end` | Thời gian kết thúc (milliseconds) |
| `file` | Đường dẫn ảnh RGBImages |

## Được dùng bởi

| Script | Mục đích |
|--------|----------|
| `generate_prompts_batch.py` | Đọc `OCR_Vie_txt_*` → tạo prompt LLM alignment (OCR ↔ ASR) |
| `generate_prompts_for_finetune.py` | Tương tự, dùng batch `07_02_2026` |

## Lưu ý

- `OCR_Vie_clean_recleaned/` dùng schema khác (start/end ms, RGBImages) và không có script hiện tại đọc trực tiếp. Dữ liệu từ pipeline Kaggle cũ, vẫn đang dùng.
- ~22MB tổng. Chứa 371 file CSV.
