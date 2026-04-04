import os
import sys
import time
import json
import shutil
import subprocess
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
from threading import Lock

import requests


if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")


# ==================== CẤU HÌNH XỬ LÝ VIDEO ====================
OUTPUT_BASE_DIR = "/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/bahnar_processed_yt_vtv5_14_03_2026"
INPUT_VIDEOS_DIR_DEFAULT = "/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/Bahnar_yt_vtv5"  # Thư mục video mặc định khi dùng --input-dir
VIDEO_EXT_DEFAULT = ".mkv"  # Đuôi file video mặc định (.mp4, .mkv, ...)
PROGRESS_FILE = "processing_progress.json"

VSF_EXE = r"/home/uet/cuongdam/S2T/Bahnar_data/VideoSubFinder_src/linux_build/install/VideoSubFinder/VideoSubFinderWXW"
USE_CUDA = True
NUM_THREADS = 8
VSF_TIMEOUT = 6000

# Output audio: FLAC, mono 16kHz (chuẩn ASR)
AUDIO_FORMAT = "flac"
AUDIO_SAMPLE_RATE = 16000
AUDIO_CHANNELS = 1  # mono

TOP = 0.4
BOTTOM = 0.09
LEFT = 0.05
RIGHT = 0.95

MAX_WORKERS = 1

START_IDX = 0
END_IDX = None

# Ảnh subtitle giữ lại sau VideoSubFinder:
#   "txt"  — chỉ TXTImages (ảnh text đã làm sạch, phù hợp OCR)
#   "rgb"  — chỉ RGBImages (ảnh màu gốc vùng phụ đề)
#   "both" — giữ cả hai
SUBTITLE_IMAGE_OUTPUT = "rgb"

print_lock = Lock()

session = requests.Session()
session.headers.update(
    {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
    }
)


# ==================== ĐỌC INPUT ====================
def read_videos_from_json(json_file):
    with open(json_file, "r", encoding="utf-8") as f:
        data = json.load(f)

    video_list = []
    for item in data:
        url = item.get("video_url") or item.get("url")
        filename = item.get("filename")
        if url and filename:
            video_list.append(
                {
                    "url": url.strip().strip('"').strip("'"),
                    "filename": filename,
                    "local_path": None,
                }
            )
    return video_list


def read_videos_from_directory(video_dir, video_ext=None):
    video_ext = (video_ext or VIDEO_EXT_DEFAULT).lower()
    if not video_ext.startswith("."):
        video_ext = "." + video_ext
    video_dir = os.path.abspath(video_dir)
    if not os.path.isdir(video_dir):
        print(f"❌ Thư mục không tồn tại: {video_dir}")
        return []

    video_list = []
    for fname in sorted(os.listdir(video_dir)):
        if fname.lower().endswith(video_ext):
            video_list.append(
                {
                    "url": None,
                    "filename": fname,
                    "local_path": os.path.join(video_dir, fname),
                }
            )

    print(f"📂 Tìm thấy {len(video_list)} file {video_ext} trong {video_dir}")
    return video_list


# ==================== HÀM HỖ TRỢ ====================
def safe_print(*args, **kwargs):
    with print_lock:
        print(*args, **kwargs)


def get_disk_usage_gb(path="."):
    try:
        folder_size = 0
        for dirpath, dirnames, filenames in os.walk(path):
            for filename in filenames:
                filepath = os.path.join(dirpath, filename)
                try:
                    folder_size += os.path.getsize(filepath)
                except Exception:
                    pass
        return folder_size / (1024**3)
    except Exception:
        return 0


def cleanup_vsf_folders(vsf_output_dir, video_name, *, subtitle_image_output=None):
    """
    Xóa thư mục trung gian của VideoSubFinder; giữ/xóa TXTImages và RGBImages theo subtitle_image_output.
    """
    mode = subtitle_image_output or SUBTITLE_IMAGE_OUTPUT
    if mode not in ("txt", "rgb", "both"):
        safe_print(f"   [{video_name}] ⚠️ subtitle_image_output không hợp lệ: {mode!r}, dùng 'txt'")
        mode = "txt"

    try:
        folders_to_remove = [
            "TXTResults",
            "ILAImages",
            "ISAImages",
            "ImagesJoined",
            "DebugImages",
            "TestImages",
        ]
        if mode == "txt":
            folders_to_remove.append("RGBImages")
        elif mode == "rgb":
            folders_to_remove.append("TXTImages")
        # mode == "both": không xóa TXTImages / RGBImages

        removed_count = 0
        for folder_name in folders_to_remove:
            folder_path = os.path.join(vsf_output_dir, folder_name)
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path)
                removed_count += 1

        if removed_count > 0:
            safe_print(f"   [{video_name}] 🧹 Đã xóa {removed_count} folders không cần thiết")
        return True
    except Exception as e:
        safe_print(f"   [{video_name}] ⚠️ Lỗi cleanup: {e}")
        return False


def save_progress(last_idx, total, completed_list, failed_list, video_steps=None):
    progress = {
        "last_completed_idx": last_idx,
        "total_videos": total,
        "completed_count": len(completed_list),
        "failed_count": len(failed_list),
        "completed_videos": completed_list,
        "failed_videos": failed_list,
        "video_steps": video_steps or {},
        "timestamp": time.time(),
    }
    try:
        with open(PROGRESS_FILE, "w", encoding="utf-8") as f:
            json.dump(progress, f, indent=2, ensure_ascii=False)
        safe_print(f"\n💾 Đã lưu tiến độ: {last_idx}/{total}")
    except Exception as e:
        safe_print(f"\n⚠️ Không thể lưu tiến độ: {e}")


def load_progress():
    try:
        if os.path.exists(PROGRESS_FILE):
            with open(PROGRESS_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


# ==================== XỬ LÝ TỪNG VIDEO ====================
def _is_valid_video(path):
    """Kiểm tra file video bằng ffprobe. Trả về True nếu đọc được."""
    result = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", path],
        capture_output=True, text=True,
    )
    return result.returncode == 0


def download_video(url, out_path, video_name):
    if os.path.exists(out_path):
        if _is_valid_video(out_path):
            safe_print(f"   [{video_name}] [skip] File đã tồn tại và hợp lệ")
            return True
        else:
            safe_print(f"   [{video_name}] ⚠️ File tồn tại nhưng bị hỏng (moov atom?), xóa và tải lại...")
            try:
                os.remove(out_path)
            except Exception:
                pass

    safe_print(f"   [{video_name}] 📥 Đang tải video...")

    try:
        with session.get(url, stream=True, timeout=120) as r:
            r.raise_for_status()

            with open(out_path, "wb") as f:
                downloaded = 0
                for chunk in r.iter_content(chunk_size=8192):
                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

            size_mb = downloaded / (1024 * 1024)
            safe_print(f"   [{video_name}] ✅ Tải xong: {size_mb:.1f} MB")
        return True
    except Exception as e:
        safe_print(f"   [{video_name}] ❌ Lỗi tải video: {e}")
        return False


def extract_audio(video_path, audio_path, video_name):
    if not _is_valid_video(video_path):
        safe_print(f"   [{video_name}] ❌ File video hỏng hoặc chưa tải xong (moov atom not found)")
        safe_print(f"      → Xóa file để tải lại lần sau: {video_path}")
        try:
            os.remove(video_path)
        except Exception:
            pass
        return False

    safe_print(f"   [{video_name}] 🎵 Đang tách audio (FLAC mono {AUDIO_SAMPLE_RATE} Hz)...")
    result = subprocess.run(
        [
            "ffmpeg", "-y", "-i", video_path,
            "-vn",
            "-ac", str(AUDIO_CHANNELS),
            "-ar", str(AUDIO_SAMPLE_RATE),
            "-c:a", "flac",
            audio_path,
        ],
        capture_output=True,
        text=True,
    )

    if result.returncode == 0:
        safe_print(f"   [{video_name}] ✅ Audio đã tách (FLAC mono {AUDIO_SAMPLE_RATE} Hz)")
        return True
    safe_print(f"   [{video_name}] ❌ Lỗi tách audio")
    if result.stderr:
        for line in result.stderr.strip().split("\n")[-6:]:
            safe_print(f"      ffmpeg: {line}")
    return False


def run_videosubfinder(video_path, output_dir, video_name, *, subtitle_image_output=None):
    mode = subtitle_image_output or SUBTITLE_IMAGE_OUTPUT
    if mode not in ("txt", "rgb", "both"):
        mode = "txt"
    need_txt_images = mode in ("txt", "both")

    safe_print(f"   [{video_name}] 🔍 Đang chạy VideoSubFinder...")

    cmd = [
        "xvfb-run", "-a",
        VSF_EXE,
        "-c",
        "-r",
        "-i",
        video_path,
        "-o",
        output_dir,
        "-ovffmpeg",
        "-te",
        str(TOP),
        "-be",
        str(BOTTOM),
        "-le",
        str(LEFT),
        "-re",
        str(RIGHT),
        "-nthr",
        str(NUM_THREADS),
    ]
    if need_txt_images:
        # Sau "-r" (index 4), trước "-i"
        cmd.insert(5, "--create_cleared_text_images")

    if USE_CUDA:
        cmd.append("-uc")

    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=VSF_TIMEOUT)
    except subprocess.TimeoutExpired:
        safe_print(f"   [{video_name}] ⏰ VideoSubFinder timeout sau {VSF_TIMEOUT}s — bỏ qua video này")
        return False

    if result.returncode == 0 or "finished" in result.stdout.lower():
        safe_print(f"   [{video_name}] ✅ VideoSubFinder hoàn tất")
        return True
    else:
        safe_print(f"   [{video_name}] ⚠️ VideoSubFinder kết thúc (code: {result.returncode})")
        if result.stderr:
            safe_print(f"   [{video_name}] --- STDERR ---")
            for line in result.stderr.strip().split("\n")[-20:]:
                safe_print(f"      {line}")
        if result.stdout:
            safe_print(f"   [{video_name}] --- STDOUT ---")
            for line in result.stdout.strip().split("\n")[-20:]:
                safe_print(f"      {line}")
        return True


def process_single_video(
    video_info,
    idx,
    total,
    output_base_dir,
    is_local,
    prev_steps=None,
    *,
    subtitle_image_output=None,
):
    """
    prev_steps: dict các bước đã làm trước đó, e.g. {"downloaded": True, "audio": True, "vsf": False}
    Trả về (success, video_name, idx, steps) — steps là trạng thái từng bước sau lần chạy này.
    """
    video_url = video_info["url"]
    video_name = video_info["filename"]
    local_path = video_info.get("local_path")

    steps = dict(prev_steps) if prev_steps else {}

    safe_print(f"\n[{idx}/{total}] 🎬 Bắt đầu: {video_name}")
    if steps:
        done_labels = [k for k, v in steps.items() if v]
        safe_print(f"   [{video_name}] ⏭️ Đã có: {', '.join(done_labels)}")

    try:
        folder_name = Path(video_name).stem
        video_folder = os.path.join(output_base_dir, folder_name)
        os.makedirs(video_folder, exist_ok=True)

        if is_local and local_path:
            video_path = local_path
        else:
            video_path = os.path.join(video_folder, video_name)

        audio_path = os.path.join(video_folder, f"{folder_name}.{AUDIO_FORMAT}")
        vsf_output_dir = os.path.join(video_folder, "subtitle_images")
        os.makedirs(vsf_output_dir, exist_ok=True)

        # Bước 1: Tải video
        if not is_local:
            if not steps.get("downloaded"):
                if not download_video(video_url, video_path, video_name):
                    return False, video_name, idx, steps
                steps["downloaded"] = True
            else:
                safe_print(f"   [{video_name}] [skip] Đã tải trước đó")

        # Bước 2: Tách audio
        if not steps.get("audio"):
            ok = extract_audio(video_path, audio_path, video_name)
            if ok:
                steps["audio"] = True
        else:
            safe_print(f"   [{video_name}] [skip] Audio đã tách trước đó")

        # Bước 3: VideoSubFinder
        if not steps.get("vsf"):
            run_videosubfinder(
                video_path,
                vsf_output_dir,
                video_name,
                subtitle_image_output=subtitle_image_output,
            )
            cleanup_vsf_folders(
                vsf_output_dir,
                video_name,
                subtitle_image_output=subtitle_image_output,
            )
            steps["vsf"] = True
        else:
            safe_print(f"   [{video_name}] [skip] VideoSubFinder đã chạy trước đó")

        if not is_local:
            try:
                os.remove(video_path)
                safe_print(f"   [{video_name}] 🗑️ Đã xóa video")
            except Exception as e:
                safe_print(f"   [{video_name}] ⚠️ Không thể xóa video: {e}")

        all_done = steps.get("audio") and steps.get("vsf")
        current_usage = get_disk_usage_gb(output_base_dir)
        safe_print(f"   [{video_name}] 💾 Dung lượng (output): {current_usage:.2f} GB")
        safe_print(f"   [{video_name}] 🎉 HOÀN TẤT\n")

        return all_done, video_name, idx, steps

    except Exception as e:
        safe_print(f"   [{video_name}] ❌ Lỗi: {e}\n")
        return False, video_name, idx, steps


# ==================== PIPELINE CHÍNH ====================
def run_processing_pipeline(
    input_json=None,
    input_dir=None,
    output_dir=None,
    max_workers=None,
    start_idx=None,
    end_idx=None,
    video_ext=None,
    subtitle_image_output=None,
):
    output_base_dir = output_dir or OUTPUT_BASE_DIR
    workers = max_workers or MAX_WORKERS
    actual_start = start_idx if start_idx is not None else START_IDX
    actual_end_cfg = end_idx if end_idx is not None else END_IDX

    os.makedirs(output_base_dir, exist_ok=True)

    print("🚀 BẮT ĐẦU PIPELINE XỬ LÝ VIDEO BAHNAR")
    print("=" * 80)

    is_local = False

    ext = (video_ext or VIDEO_EXT_DEFAULT).lower()
    if not ext.startswith("."):
        ext = "." + ext
    if input_dir:
        video_list = read_videos_from_directory(input_dir, video_ext=ext)
        is_local = True
        if not video_list:
            print(f"❌ Không tìm thấy file {ext} trong: {input_dir}")
            return
    elif input_json:
        if not os.path.exists(input_json):
            print(f"❌ Không tìm thấy file input: {input_json}")
            return
        video_list = read_videos_from_json(input_json)
    else:
        default_json = "new_videos.json"
        if not os.path.exists(default_json):
            print(f"❌ Không tìm thấy file input mặc định: {default_json}. Hãy chỉ định --input-json hoặc --input-dir.")
            return
        video_list = read_videos_from_json(default_json)

    prev_progress = load_progress()
    already_done = set()
    prev_video_steps = {}  # {filename: {downloaded, audio, vsf}}
    if prev_progress:
        print("\n📋 Tìm thấy tiến độ cũ:")
        print(f"   - Đã xử lý: {prev_progress['last_completed_idx']}/{prev_progress['total_videos']}")
        print(f"   - Thành công: {prev_progress['completed_count']}, Thất bại: {prev_progress['failed_count']}")
        already_done = set(prev_progress.get("completed_videos", []))
        prev_video_steps = prev_progress.get("video_steps", {})
        if already_done:
            print(f"   - Bỏ qua {len(already_done)} video đã thành công trước đó")
        partial = {k: v for k, v in prev_video_steps.items() if k not in already_done and any(v.values())}
        if partial:
            print(f"   - Resume từng bước cho {len(partial)} video chưa hoàn tất")

    print(f"\n📄 Tổng số video: {len(video_list)}")

    actual_end = actual_end_cfg if actual_end_cfg is not None else len(video_list)
    actual_end = min(actual_end, len(video_list))

    img_mode = subtitle_image_output if subtitle_image_output is not None else SUBTITLE_IMAGE_OUTPUT
    if img_mode not in ("txt", "rgb", "both"):
        print(f"⚠️  --subtitle-image-output không hợp lệ: {img_mode!r}, dùng '{SUBTITLE_IMAGE_OUTPUT}'")
        img_mode = SUBTITLE_IMAGE_OUTPUT

    video_subset = [v for v in video_list[actual_start:actual_end] if v["filename"] not in already_done]

    print(f"   → Range xử lý: video {actual_start + 1} đến {actual_end}")
    print(f"   → Số video sẽ xử lý: {len(video_subset)}")
    print(f"   → Workers: {workers}")
    print(f"   → Output: {output_base_dir}/")
    print(f"   → Ảnh subtitle giữ lại: {img_mode} (TXTImages / RGBImages theo cấu hình)")
    if is_local:
        print(f"   → Mode: local (không download)")

    print("\n📋 Danh sách video trong range:")
    for idx, v in enumerate(video_subset[:5], actual_start + 1):
        print(f"   {idx}. {v['filename']}")
    if len(video_subset) > 5:
        print(f"   ... và {len(video_subset) - 5} videos khác")

    initial_usage = get_disk_usage_gb(output_base_dir)
    print(f"\n💾 Dung lượng ban đầu (output): {initial_usage:.2f} GB")

    print("\n⚙️ BẮT ĐẦU XỬ LÝ...")
    print("=" * 80)

    start_time = time.time()
    success_count = 0
    fail_count = 0
    completed_videos = list(already_done)  # giữ lại các video đã xong từ lần trước
    failed_videos = []
    last_completed_idx = actual_start - 1
    video_steps = dict(prev_video_steps)  # copy để cập nhật trong quá trình chạy
    steps_lock = Lock()

    with ThreadPoolExecutor(max_workers=workers) as executor:
        futures = {}
        for i, video_info in enumerate(video_subset):
            actual_idx = actual_start + i + 1
            fname = video_info["filename"]
            future = executor.submit(
                process_single_video,
                video_info,
                actual_idx,
                len(video_list),
                output_base_dir,
                is_local,
                prev_video_steps.get(fname, {}),
                subtitle_image_output=img_mode,
            )
            futures[future] = (actual_idx, fname)

        for future in as_completed(futures):
            actual_idx, video_name = futures[future]
            try:
                success, name, idx, steps = future.result()

                with steps_lock:
                    video_steps[name] = steps

                if success:
                    success_count += 1
                    completed_videos.append(name)
                    last_completed_idx = max(last_completed_idx, actual_idx)
                else:
                    fail_count += 1
                    failed_videos.append(name)
                    last_completed_idx = max(last_completed_idx, actual_idx)

            except Exception as e:
                safe_print(f"   ❌ Exception cho {video_name}: {e}")
                fail_count += 1
                failed_videos.append(video_name)

            if (success_count + fail_count) % 5 == 0:
                with steps_lock:
                    save_progress(last_completed_idx, len(video_list), completed_videos, failed_videos, video_steps)

    elapsed_time = time.time() - start_time
    final_usage = get_disk_usage_gb(output_base_dir)

    save_progress(last_completed_idx, len(video_list), completed_videos, failed_videos, video_steps)

    print("\n" + "=" * 80)
    print("🏁 HOÀN TẤT!")
    print(f"   ✅ Thành công: {success_count}/{len(video_subset)} videos")
    print(f"   ❌ Thất bại: {fail_count}/{len(video_subset)} videos")
    print(f"   ⏱️ Thời gian: {elapsed_time/60:.1f} phút ({elapsed_time:.0f}s)")
    print(f"   💾 Dung lượng (output): {initial_usage:.2f} GB → {final_usage:.2f} GB")
    print(f"   📂 Kết quả: {output_base_dir}/")
    print(f"   📍 Vị trí: video {actual_start + 1} → {last_completed_idx}")

    if failed_videos:
        print(f"\n❌ Các video thất bại ({len(failed_videos)}):")
        for name in failed_videos[:10]:
            print(f"   - {name}")
        if len(failed_videos) > 10:
            print(f"   ... và {len(failed_videos) - 10} videos khác")

    print("=" * 80)


def main():
    parser = argparse.ArgumentParser(description="Process Bahnar videos: extract audio + subtitle images")

    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument("--input-json", type=str, help="File JSON chứa danh sách video (có video_url + filename)")
    input_group.add_argument("--input-dir", type=str, default=INPUT_VIDEOS_DIR_DEFAULT, help=f"Thư mục chứa file video đã tải sẵn (mặc định: {INPUT_VIDEOS_DIR_DEFAULT})")

    parser.add_argument("--output-dir", type=str, default=None, help=f"Thư mục output (mặc định: {OUTPUT_BASE_DIR})")
    parser.add_argument("--video-ext", type=str, default=VIDEO_EXT_DEFAULT, help=f"Đuôi file video (mặc định: {VIDEO_EXT_DEFAULT}, vd: .mp4, .mkv)")
    parser.add_argument("--workers", type=int, default=None, help=f"Số workers song song (mặc định: {MAX_WORKERS})")
    parser.add_argument("--start", type=int, default=None, help="Index bắt đầu (0-based)")
    parser.add_argument("--end", type=int, default=None, help="Index kết thúc (exclusive)")
    parser.add_argument(
        "--subtitle-image-output",
        type=str,
        default=None,
        choices=("txt", "rgb", "both"),
        help=(
            "Giữ thư mục ảnh nào sau VideoSubFinder: "
            "txt=chỉ TXTImages, rgb=chỉ RGBImages, both=cả hai "
            f"(mặc định trong code: {SUBTITLE_IMAGE_OUTPUT})"
        ),
    )

    args = parser.parse_args()

    run_processing_pipeline(
        input_json=args.input_json,
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        max_workers=args.workers,
        start_idx=args.start,
        end_idx=args.end,
        video_ext=args.video_ext,
        subtitle_image_output=args.subtitle_image_output,
    )


if __name__ == "__main__":
    main()
