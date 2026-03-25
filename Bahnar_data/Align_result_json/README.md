# Align_result_json/

Kết quả alignment giữa OCR tiếng Việt và ASR tiếng Bahnar, được tạo bởi LLM.

## Cấu trúc

```
Align_result_json/
└── Temp_results/
    ├── align_07_02_2026/       # Kết quả alignment batch 07/02/2026 (25 files)
    │   └── <video_name>.json
    └── align_03_03_2026/       # Kết quả alignment batch 03/03/2026 (39 files)
        └── <video_name>.json
```

## Quy trình tạo

1. `generate_prompts_batch.py` tạo prompt chứa:
   - **Master Timeline**: ASR segments (Bahnar + bản dịch Việt từ T2TT)
   - **OCR Pool**: Các dòng OCR tiếng Việt (từ subtitle)
2. LLM (Gemini/thủ công qua web) align OCR text với timeline ASR
3. `backfill_bahnar_transcript.py` điền `bahnar_transcript` từ ASR CSV vào JSON

## Format JSON

Mỗi file là một JSON array:

```json
[
  {
    "id": 0,
    "start": 30.112,
    "end": 86.208,
    "vietnamese_translation": "Kính chào bà con và các bạn...",
    "bahnar_transcript": "zŏ ngô kuh kon plê păng đơ..."
  },
  {
    "id": 1,
    "start": 86.208,
    "end": 120.5,
    "vietnamese_translation": "...",
    "bahnar_transcript": "..."
  }
]
```

| Field | Type | Mô tả |
|-------|------|-------|
| `id` | int | Index segment (0-based) |
| `start` | float | Thời gian bắt đầu (giây) |
| `end` | float | Thời gian kết thúc (giây) |
| `vietnamese_translation` | string | Bản dịch tiếng Việt (từ OCR subtitle) |
| `bahnar_transcript` | string | Phiên âm tiếng Bahnar (từ ASR) |

## Được dùng bởi

| Script | Mục đích |
|--------|----------|
| `json_to_audio_csv.py` | Cắt audio theo timestamp → tạo training manifest |
| `check_translation_ratio.py` | Kiểm tra tỉ lệ dài/ngắn bất thường |

## Lưu ý

- Folder `Temp_results` gợi ý đây là kết quả tạm, có thể được cập nhật qua nhiều vòng alignment.
- Mỗi vòng alignment (Translate → Prompts_1, Master → Prompts_2) có thể tạo ra phiên bản mới.
- Kết quả từ đây là input chính để tạo training data cho cả T2TT model và manifest cuối cùng.
