# Raw_videos_data/

Chứa video gốc, audio đã tách, và subtitle images từ các chương trình tiếng Bahnar trên gialaitv.vn.

## Cấu trúc

```
Raw_videos_data/
├── kaggle_output/                    # Pipeline ban đầu chạy trên Kaggle
│   └── crawl_*/                      # Audio + subtitle images (batch cũ)
├── bahnar_processed_07_02_2026/      # Batch crawl ngày 07/02/2026
│   └── <video_name>/
│       ├── <video_name>.m4a          # Audio tách từ MP4 (ffmpeg)
│       └── subtitle_images/
│           ├── TXTImages/            # Subtitle images cho OCR (dùng hiện tại)
│           └── RGBImages/            # Subtitle images gốc (pipeline cũ)
└── bahnar_processed_03_03_2026/      # Batch crawl ngày 03/03/2026
    └── (cấu trúc tương tự)
```

## Tạo bởi

**`crawl_and_process_bahnar.py`** (ở thư mục cha)

Quy trình:
1. Crawl danh sách video từ gialaitv.vn (BeautifulSoup)
2. Download MP4
3. Tách audio `.m4a` bằng ffmpeg
4. Chạy VideoSubFinder (qua wine trên Linux) để trích subtitle images

## Được dùng bởi

| Script | Đọc gì |
|--------|---------|
| `vad_asr_pipeline.py` | Audio `.m4a` → VAD + ASR |
| `batch_ocr_all_videos.py` | `TXTImages/*.jpeg` → OCR tiếng Việt |
| `json_to_audio_csv.py` | Audio `.m4a` (từ `kaggle_output/`) → cắt segment |

## Lưu ý

- **kaggle_output/**: Batch đầu tiên, pipeline chạy trên Kaggle rồi download về. Một số script cũ tham chiếu `RGBImages` từ đây.
- **bahnar_processed_\*/**: Batch mới hơn, chạy local. Dùng `TXTImages` cho OCR.
- Folder này chiếm ~7.4GB, chủ yếu là audio. **Không nên đưa vào Git.**
