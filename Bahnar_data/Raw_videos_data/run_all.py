"""
Chạy pipeline đầy đủ: crawl video mới từ gialaitv.vn rồi process (tách audio + subtitle images).
Tương đương với flow cũ trong crawl_and_process_bahnar.py, nhưng mọi config được tập trung ở đây.

Trạng thái crawl (existing/new videos, tiến độ process) nằm trong State_crawl_videos.

Usage:
    python run_all.py

Đặt SKIP_CRAWL = True để chỉ chạy process, dùng new_videos.json hiện có trong State_crawl_videos.
"""

from datetime import date
from pathlib import Path

import crawl_bahnar as crawl
import process_bahnar as process


# Thư mục chứa existing_videos.json, new_videos.json, processing_progress.json
STATE_CRAWL_VIDEOS_DIR = Path(
    "/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/State_crawl_videos"
)

# ==================== CONFIG CRAWL ====================
CRAWL_BASE = "https://gialaitv.vn"
CRAWL_CATEGORIES = [
    "https://gialaitv.vn/category/tieng-dan-toc/tong-hop-bahnar/",
    "https://gialaitv.vn/category/tieng-dan-toc/thoi-su-bahnar/",
]
CRAWL_MATCHED_FILE = str(STATE_CRAWL_VIDEOS_DIR / "existing_videos.json")
CRAWL_NEW_VIDEOS_FILE = str(STATE_CRAWL_VIDEOS_DIR / "new_videos.json")
CRAWL_MAX_PAGES = 4
# True: bỏ qua crawl, process trực tiếp từ CRAWL_NEW_VIDEOS_FILE
SKIP_CRAWL = False


# ==================== CONFIG PROCESS ====================
DATE_TAG = date.today().strftime("%d_%m_%Y")
PROCESS_OUTPUT_BASE_DIR = f"bahnar_processed_{DATE_TAG}"
PROCESS_PROGRESS_FILE = str(STATE_CRAWL_VIDEOS_DIR / "processing_progress.json")

PROCESS_VSF_EXE = (
    "/home/uet/cuongdam/S2T/Bahnar_data/VideoSubFinder_src/linux_build/"
    "install/VideoSubFinder/VideoSubFinderWXW"
)
PROCESS_USE_CUDA = True
PROCESS_NUM_THREADS = 4
PROCESS_VSF_TIMEOUT = 6000

PROCESS_TOP = 0.22
PROCESS_BOTTOM = 0.09
PROCESS_LEFT = 0.05
PROCESS_RIGHT = 0.95

PROCESS_MAX_WORKERS = 1

PROCESS_START_IDX = 0
PROCESS_END_IDX = None


def apply_crawl_config():
    """Ghi đè config trong crawl_bahnar bằng giá trị ở đây."""

    crawl.BASE = CRAWL_BASE
    crawl.CATEGORIES = CRAWL_CATEGORIES
    crawl.MATCHED_FILE = CRAWL_MATCHED_FILE
    crawl.NEW_VIDEOS_FILE = CRAWL_NEW_VIDEOS_FILE
    crawl.MAX_PAGES = CRAWL_MAX_PAGES


def apply_process_config():
    """Ghi đè config trong process_bahnar bằng giá trị ở đây."""

    process.OUTPUT_BASE_DIR = PROCESS_OUTPUT_BASE_DIR
    process.PROGRESS_FILE = PROCESS_PROGRESS_FILE

    process.VSF_EXE = PROCESS_VSF_EXE
    process.USE_CUDA = PROCESS_USE_CUDA
    process.NUM_THREADS = PROCESS_NUM_THREADS
    process.VSF_TIMEOUT = PROCESS_VSF_TIMEOUT

    process.TOP = PROCESS_TOP
    process.BOTTOM = PROCESS_BOTTOM
    process.LEFT = PROCESS_LEFT
    process.RIGHT = PROCESS_RIGHT

    process.MAX_WORKERS = PROCESS_MAX_WORKERS

    process.START_IDX = PROCESS_START_IDX
    process.END_IDX = PROCESS_END_IDX


if __name__ == "__main__":
    # Áp dụng config tập trung
    apply_crawl_config()
    apply_process_config()

    # 1) Crawl để tạo JSON mới (có thể tắt bằng SKIP_CRAWL)
    if SKIP_CRAWL:
        print("⏭️ SKIP_CRAWL=True — bỏ qua crawl, dùng:", CRAWL_NEW_VIDEOS_FILE)
    else:
        crawl.crawl_categories()

    # 2) Process các video trong JSON
    process.run_processing_pipeline(input_json=CRAWL_NEW_VIDEOS_FILE)
