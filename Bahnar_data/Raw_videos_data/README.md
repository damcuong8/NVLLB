# Raw_videos_data

Thư mục làm việc cho **video / audio / ảnh phụ đề** phục vụ pipeline tiếng Bahnar: nguồn chính là [gialaitv.vn](https://gialaitv.vn) (chuyên mục Bahnar) và bổ sung qua **YouTube** (playlist). Dữ liệu đã xử lý thường rất nặng — **không commit vào Git**.

## Cấu trúc thư mục (ý tưởng)

```
Raw_videos_data/
├── State_crawl_videos/          # Trạng thái crawl + process (gialaitv)
│   ├── existing_videos.json
│   ├── new_videos.json
│   └── processing_progress.json
├── bahnar_processed_<tag>/      # Mỗi lần chạy pipeline tạo một batch (tag = ngày hoặc tên playlist)
│   └── <tên_video>/
│       ├── <tên_video>.flac     # Audio: mono 16 kHz (ffmpeg), chuẩn cho ASR
│       └── subtitle_images/
│           ├── TXTImages/         # Ảnh phụ đề cho OCR (tùy cấu hình VideoSubFinder)
│           └── RGBImages/
├── crawl_bahnar.py              # Crawl danh sách + link MP4 từ gialaitv (BeautifulSoup)
├── process_bahnar.py            # Tải video, tách audio, chạy VideoSubFinder
├── run_all.py                   # Gộp crawl (gialaitv) + process, config tập trung
├── crawl_playlist_yt.py         # Chỉ tải video từ nhiều playlist YouTube (yt-dlp), có state resume
├── download_and_process_playlist.py   # Một playlist: tải + process (audio + subtitle images) liên tục
└── README.md
```

Có thể còn các thư mục batch cũ (ví dụ `kaggle_output/`, `Bahnar_yt_vtv5/`, `downloads/`, `state/`) tùy lịch sử chạy — cấu trúc con của từng batch vẫn theo mẫu `<video>/` như trên.

## Luồng chính

### 1. Gialaitv: crawl + xử lý (`run_all.py`)

Điểm vào khuyến nghị khi lấy tin mới từ site.

- Chạy từ thư mục này (hoặc bất kỳ đâu, nhưng **output mặc định** là đường dẫn *tương đối* theo cwd):

  ```bash
  cd /home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data
  python run_all.py
  ```

- **State** JSON nằm trong `State_crawl_videos/` (đường dẫn tuyệt đối trong `run_all.py`).
- **Thư mục output process**: mặc định `bahnar_processed_<dd_mm_yyyy>` (ngày theo máy khi chạy), ghi đè `process_bahnar.OUTPUT_BASE_DIR`.
- Trong `run_all.py`: đặt `SKIP_CRAWL = True` nếu chỉ muốn chạy lại bước process từ `new_videos.json` hiện có.

Module tách: `crawl_bahnar.py` (crawl), `process_bahnar.py` (download + ffmpeg + VideoSubFinder).

### 2. Chỉ xử lý hoặc chỉnh tham số (`process_bahnar.py`)

CLI đầy đủ: `--input-json`, `--input-dir`, `--output-dir`, `--workers`, `--start` / `--end`, `--subtitle-image-output` (`txt` | `rgb` | `both`), `--video-ext`.

```bash
python process_bahnar.py --help
```

Mặc định trong file có `OUTPUT_BASE_DIR` và `INPUT_VIDEOS_DIR_DEFAULT` tuyệt đối — dùng khi gọi trực tiếp script; `run_all.py` sẽ ghi đè output theo ngày.

### 3. YouTube

| Script | Vai trò |
|--------|---------|
| `crawl_playlist_yt.py` | Liệt kê + tải video từ nhiều playlist, trùng lặp giữa playlist được bỏ qua, có state để resume (`--output-dir`, `--state-dir`). |
| `download_and_process_playlist.py` | Một playlist: producer tải (staging) + consumer gọi logic từ `process_bahnar` (audio + subtitle); progress trong `playlist_pipeline_progress.json` dưới `--output-dir`. |

Cần **yt-dlp**, **ffmpeg**; tùy chọn cookie YouTube nếu bị giới hạn.

## Phụ thuộc hệ thống

- **Python**: `requests`, `beautifulsoup4`, `yt-dlp` (cho luồng YouTube).
- **ffmpeg**: tách audio.
- **VideoSubFinder**: binary Linux (đường dẫn cấu hình trong `run_all.py` / `process_bahnar.py`, ví dụ `VideoSubFinder_src/linux_build/.../VideoSubFinderWXW`).

## Được dùng tiếp bởi (trong repo `Bahnar_data`)

| Thành phần | Đường dẫn | Đọc gì |
|------------|-----------|--------|
| VAD + ASR | `VAD_ASR_results/vad_asr_pipeline.py` (và merge) | Audio đã tách (ví dụ `.flac`) |
| OCR phụ đề | `OCR_results/batch_ocr_all_videos.py` | `subtitle_images/TXTImages/` (hoặc tương đương tùy batch) |
| Cắt segment từ JSON | `json_to_audio_csv.py` | Audio / metadata tùy cấu hình script |

## Lưu ý

- **Cwd và output**: `run_all.py` dùng `bahnar_processed_<ngày>` tương đối — thư mục output nằm dưới **thư mục làm việc hiện tại** khi chạy Python.
- **Ảnh phụ đề**: mặc định trong `process_bahnar` có thể là `rgb` / `txt` / `both` tùy `SUBTITLE_IMAGE_OUTPUT` và CLI; batch cũ có thể khác batch mới — kiểm tra từng thư mục trước khi chạy OCR.
- Giữ `State_crawl_videos/` và file `*_progress.json` trong các batch nếu cần **chạy lại an toàn** (resume, bỏ qua video đã xong).
