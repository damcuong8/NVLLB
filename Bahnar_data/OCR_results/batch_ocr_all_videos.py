#!/usr/bin/env python3
"""
Batch OCR for all videos under TXTImages (each subdir of kaggle_output = one video).
Saves results to OCR_Vie/{video_name}.csv
"""

import argparse
import json
import os
import math
import re
import time
import unicodedata
import concurrent.futures
from pathlib import Path
from PIL import Image
from tqdm.auto import tqdm
import pandas as pd
from rapidfuzz import fuzz

# --- chandra / model imports ---
from chandra.model.hf import generate_hf
from chandra.model.schema import BatchInputItem
from chandra.output import parse_markdown

# ----------------- CONFIG -----------------
OCR_RESULTS_ROOT = Path("/home/uet/cuongdam/S2T/Bahnar_data/OCR_results")
# Cache Hugging Face / transformers downloads (models, tokenizer) under OCR_results
HF_MODEL_CACHE_DIR = OCR_RESULTS_ROOT / "huggingface_cache"
# Folder chứa các file JSON theo dõi tiến độ OCR
OCR_PROGRESS_DIR = OCR_RESULTS_ROOT / "OCR_progress"

DATE_TAG = "22_03_2026"
INPUT_DIR = Path(f"/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/bahnar_processed_{DATE_TAG}")
OUTPUT_BASE_DIR = OCR_RESULTS_ROOT / f"OCR_Vie_txt_{DATE_TAG}"
BATCH_SIZE = 1  # Tăng batch size vì ảnh đã fixed crop, cùng kích thước
NUM_WORKERS = 4  # Số luồng CPU để load ảnh song song
MAX_WIDTH = 768  # Max width for resizing images
PROMPT_TYPE = "ocr"
MAX_NEW_TOKENS = 80
OCR_RAW_TEXT_PROMPT = """
You are an OCR system. Extract all visible text and return plain text only, with NO line breaks (join lines with single spaces).

Rules:
- OUTPUT ONLY the extracted text (no HTML, JSON, tags, metadata, or descriptions).
- Preserve original characters, case, punctuation, and Vietnamese diacritics.
- Do not infer or add missing words.
- If no text is present, return an empty string.
""".strip()


# ----------------- PROGRESS MANAGEMENT -----------------

def _progress_file(out_dir: Path) -> Path:
    """File JSON tổng cho một lần chạy (theo output dir)."""
    OCR_PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    tag = out_dir.name  # e.g. OCR_Vie_txt_22_03_2026
    return OCR_PROGRESS_DIR / f"{tag}_progress.json"


def _video_progress_file(video_name: str) -> Path:
    """File JSON riêng cho từng video (lưu step-level detail)."""
    OCR_PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    return OCR_PROGRESS_DIR / f"{video_name}.json"


def load_ocr_progress(out_dir: Path):
    """Đọc progress tổng. Trả về dict hoặc None nếu chưa có."""
    pf = _progress_file(out_dir)
    try:
        if pf.exists():
            with open(pf, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def save_ocr_progress(out_dir: Path, completed: list, failed: list, video_steps: dict):
    """Ghi progress tổng ra JSON."""
    pf = _progress_file(out_dir)
    OCR_PROGRESS_DIR.mkdir(parents=True, exist_ok=True)
    data = {
        "output_dir": str(out_dir),
        "completed_count": len(completed),
        "failed_count": len(failed),
        "completed_videos": completed,
        "failed_videos": failed,
        "video_steps": video_steps,
        "timestamp": time.time(),
    }
    with open(pf, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    print(f"💾 Progress đã lưu: {len(completed)} xong, {len(failed)} lỗi → {pf.name}")


def save_video_progress(video_name: str, steps: dict, extra: dict = None):
    """Ghi file JSON riêng cho một video (bước ocr, clean, số rows…)."""
    vf = _video_progress_file(video_name)
    data = {"video": video_name, "steps": steps, "timestamp": time.time()}
    if extra:
        data.update(extra)
    with open(vf, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def load_video_progress(video_name: str):
    """Đọc file JSON riêng của video. Trả về dict hoặc None."""
    vf = _video_progress_file(video_name)
    try:
        if vf.exists():
            with open(vf, "r", encoding="utf-8") as f:
                return json.load(f)
    except Exception:
        pass
    return None


def my_load_model(device: str = None, dtype: str = None):
    """
    Load model giống như my_load_model() trong OCR_vi.ipynb
    """
    HF_MODEL_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    # Hub/tokenizer dùng cùng cây cache (tránh tải lại vào ~/.cache khi có thể)
    os.environ.setdefault("HF_HOME", str(HF_MODEL_CACHE_DIR))

    import torch
    from transformers import Qwen3VLForConditionalGeneration, Qwen3VLProcessor
    from chandra.settings import Settings

    # Set environment variables nếu được chỉ định
    if device:
        os.environ["TORCH_DEVICE"] = device
    if dtype:
        os.environ["TORCH_DTYPE"] = dtype

    settings = Settings()
    cache_dir = str(HF_MODEL_CACHE_DIR)
    
    device_map = "auto"
    if settings.TORCH_DEVICE:
        device_map = {"": settings.TORCH_DEVICE}

    kwargs = {
        "dtype": torch.bfloat16,
        "device_map": device_map,
    }
    if settings.TORCH_ATTN:
        kwargs["attn_implementation"] = settings.TORCH_ATTN

    model = Qwen3VLForConditionalGeneration.from_pretrained(
        settings.MODEL_CHECKPOINT, cache_dir=cache_dir, **kwargs
    )
    model = model.eval()
    processor = Qwen3VLProcessor.from_pretrained(
        settings.MODEL_CHECKPOINT, cache_dir=cache_dir
    )
    model.processor = processor
    return model


def find_all_txtimage_dirs(kaggle_dir):
    """Find all video dirs: each direct subdir of kaggle_output is a video (images from TXTImages tree)."""
    k = Path(kaggle_dir)
    if not k.is_dir():
        return []
    txt_dirs = [p for p in k.iterdir() if p.is_dir()]
    return sorted(txt_dirs)


def get_video_name(txt_dir):
    """Get video name from path (directory name)."""
    return Path(txt_dir).name

def resize_image_if_needed(img, max_width=768):
    """
    Resize image to max_width if the width exceeds it, maintaining aspect ratio.
    
    Args:
        img: PIL Image object
        max_width: Maximum width in pixels
    
    Returns:
        Resized PIL Image object
    """
    width, height = img.size
    if width > max_width:
        ratio = max_width / width
        new_height = int(height * ratio)
        img = img.resize((max_width, new_height), Image.Resampling.LANCZOS)
    return img

def load_image_item(fp):
    """Load single image item (used for parallel loading)"""
    try:
        pil = resize_image_if_needed(Image.open(fp))
        pil.load()  # QUAN TRỌNG: Force load dữ liệu từ đĩa vào RAM ngay lập tức
        item = BatchInputItem(image=pil, prompt=OCR_RAW_TEXT_PROMPT, prompt_type=PROMPT_TYPE)
        return item, fp, None
    except Exception as e:
        return None, fp, str(e)

def ocr_single_video(txt_dir, model, video_name, output_dir, batch_size, *, force=False, num_workers=NUM_WORKERS):
    """OCR all images in a single TXTImages directory.

    Returns:
        True  — đã xử lý thành công (hoặc đã skip vì CSV hợp lệ)
        False — không có ảnh hoặc gặp lỗi nghiêm trọng
    """
    output_csv = output_dir / f"{video_name}.csv"

    # Check if file exists and is valid (not empty and has data)
    if output_csv.exists() and not force:
        if output_csv.stat().st_size == 0:
            print(f"⚠️  File {video_name}.csv exists but is empty, will re-run OCR")
        else:
            try:
                df_check = pd.read_csv(output_csv)
                if len(df_check) > 0:
                    print(f"⚠️  Skipped {video_name} (already exists with {len(df_check)} rows, use --force to re-run)")
                    return True
                else:
                    print(f"⚠️  File {video_name}.csv exists but has no data rows, will re-run OCR")
            except Exception as e:
                print(f"⚠️  File {video_name}.csv exists but cannot be read ({e}), will re-run OCR")
    
    # Gather image files
    files = []
    for root, _, filenames in os.walk(txt_dir):
        for fn in filenames:
            if fn.lower().endswith((".png", ".jpg", ".jpeg", ".bmp", ".tiff")):
                files.append(os.path.join(root, fn))
    files = sorted(files)
    
    if not files:
        print(f"⚠️  No images found in {txt_dir}")
        return False
    
    print(f"\nProcessing: {video_name} ({len(files)} images)")
    
    # Batch processing với parallel loading
    results = []
    n_batches = math.ceil(len(files) / batch_size)
    
    for i in tqdm(range(n_batches), desc=f"Batches ({video_name})"):
        batch_files_paths = files[i * batch_size:(i + 1) * batch_size]
        batch_inputs = []
        valid_files = []
        
        # LOAD ẢNH SONG SONG (Parallel I/O)
        # Thay vì vòng lặp for đơn thuần, dùng ThreadPool để đọc đĩa nhanh hơn
        with concurrent.futures.ThreadPoolExecutor(max_workers=num_workers) as executor:
            # map trả về iterator theo đúng thứ tự của list đầu vào
            loaded_results = list(executor.map(load_image_item, batch_files_paths))
        
        # Gom kết quả load
        for item, fp, err in loaded_results:
            if err:
                print(f"Lỗi đọc file {fp}: {err}")
                results.append({"file": fp, "text": "", "raw_markdown": "", "error": err})
            else:
                batch_inputs.append(item)
                valid_files.append(fp)
        
        if not batch_inputs:
            continue
        
        # RUN INFERENCE (GPU)
        try:
            batch_outs = generate_hf(batch_inputs, model, max_output_tokens=MAX_NEW_TOKENS)
            
            # Xử lý nếu output không phải list (trường hợp batch=1 hoặc thư viện trả về object lẻ)
            if not isinstance(batch_outs, (list, tuple)):
                batch_outs = [batch_outs]
            
            # Kiểm tra tính toàn vẹn (số input == số output)
            if len(batch_outs) != len(valid_files):
                print(f"⚠️  Cảnh báo: Gửi {len(valid_files)} ảnh nhưng nhận {len(batch_outs)} kết quả tại batch {i}.")
                # Ghi nhận lỗi thay vì chạy lại từng ảnh (để tránh chậm)
                for fp in valid_files:
                    results.append({"file": fp, "text": "", "raw_markdown": "", "error": "Mismatch input/output count"})
                continue
            
            # Parse kết quả
            for fp, out in zip(valid_files, batch_outs):
                md = out.raw if hasattr(out, "raw") else str(out)
                text = parse_markdown(md)
                results.append({"file": fp, "text": text, "raw_markdown": md, "error": ""})
        
        except Exception as e:
            print(f"❌ Lỗi model tại batch {i}: {e}")
            # Ghi log lỗi cho cả batch để không mất dấu file nào đã fail
            for fp in valid_files:
                results.append({"file": fp, "text": "", "raw_markdown": "", "error": f"Model Error: {e}"})
    
    # Save results
    df = pd.DataFrame(results)
    df.to_csv(output_csv, index=False, encoding='utf-8-sig')
    print(f"✅ Saved {len(df)} rows to {output_csv}")
    return True


# ======================== CLEANING FUNCTIONS ========================

def _count_letters(text):
    """Count Unicode letter characters (Latin + Vietnamese diacritics)."""
    return sum(1 for c in text if unicodedata.category(c).startswith('L'))


def _is_all_caps_no_lower(text):
    """True if text contains uppercase letters but zero lowercase letters.
    Handles Vietnamese diacritics (Ắ=Lu, ắ=Ll) correctly via unicodedata."""
    has_upper = False
    for c in text:
        cat = unicodedata.category(c)
        if cat == 'Ll':
            return False
        if cat == 'Lu':
            has_upper = True
    return has_upper


def _should_remove_row(raw_md):
    """Decide whether a row should be dropped based on raw_markdown content."""
    if pd.isna(raw_md) or not isinstance(raw_md, str):
        return True

    text = raw_md.strip()
    if not text:
        return True

    # Strip HTML/markdown tags for letter counting
    text_plain = re.sub(r'<[^>]+>', '', text)
    text_plain = re.sub(r'!\[.*?\]\(.*?\)', '', text_plain)

    if _count_letters(text_plain) < 3:
        return True

    if _is_all_caps_no_lower(text_plain):
        return True

    return False


_TS_RE = re.compile(r'(\d+_\d+_\d+_\d+)__(\d+_\d+_\d+_\d+)')


def _merge_file_timestamps(first_path: str, last_path: str) -> str:
    """Combine start timestamp of first file with end timestamp of last file.

    Filename format: {h}_{mm}_{ss}_{ms}__{h}_{mm}_{ss}_{ms}_{hash}.ext
    Returns merged string '{start}__{end}' when parse succeeds,
    otherwise falls back to '{first_path} | {last_path}'.
    """
    m_first = _TS_RE.search(Path(first_path).name)
    m_last  = _TS_RE.search(Path(last_path).name)
    if m_first and m_last:
        return f"{m_first.group(1)}__{m_last.group(2)}"
    return f"{first_path} | {last_path}"


def _merge_adjacent_duplicates(df, similarity_threshold=85):
    """Merge consecutive rows whose raw_markdown is identical or near-identical.

    The file column of the merged row contains the combined timestamp range:
    start time from the first row and end time from the last row.
    """
    if len(df) == 0:
        return df

    merged_rows = []
    i = 0
    while i < len(df):
        row = df.iloc[i].to_dict()
        current_md = str(row.get('raw_markdown', '')).strip()
        first_file = str(row.get('file', ''))
        last_file  = first_file
        count = 1

        j = i + 1
        while j < len(df):
            next_md = str(df.iloc[j]['raw_markdown']).strip()
            if fuzz.ratio(current_md, next_md) >= similarity_threshold:
                last_file = str(df.iloc[j]['file'])
                count += 1
                j += 1
            else:
                break

        if count > 1:
            row['file'] = _merge_file_timestamps(first_file, last_file)

        merged_rows.append(row)
        i = j

    return pd.DataFrame(merged_rows).reset_index(drop=True)


def clean_ocr_csv(csv_path):
    """Clean a single OCR CSV file in-place and return stats."""
    try:
        df = pd.read_csv(csv_path)
    except Exception as e:
        print(f"  ❌ Cannot read {csv_path.name}: {e}")
        return None

    if 'raw_markdown' not in df.columns:
        print(f"  ⚠️  {csv_path.name}: No 'raw_markdown' column, skipping")
        return None

    rows_before = len(df)

    mask = df['raw_markdown'].apply(lambda x: not _should_remove_row(x))
    df = df[mask].reset_index(drop=True)
    rows_after_filter = len(df)

    df = _merge_adjacent_duplicates(df)
    rows_after = len(df)

    df.to_csv(csv_path, index=False, encoding='utf-8-sig')

    removed = rows_before - rows_after_filter
    merged = rows_after_filter - rows_after
    print(f"  ✅ {csv_path.name}: {rows_before} → {rows_after} rows "
          f"(filtered {removed}, merged {merged})")
    return {'before': rows_before, 'after': rows_after,
            'filtered': removed, 'merged': merged}


def clean_all_ocr_csvs(output_dir):
    """Clean all OCR CSV files in output_dir after OCR processing."""
    csv_files = sorted(Path(output_dir).glob("*.csv"))
    if not csv_files:
        print("No CSV files found to clean.")
        return

    print(f"\n{'=' * 60}")
    print("CLEANING OCR CSV FILES")
    print(f"{'=' * 60}")
    print(f"Found {len(csv_files)} CSV files to clean\n")

    total_before = total_after = total_filtered = total_merged = 0
    for csv_file in csv_files:
        stats = clean_ocr_csv(csv_file)
        if stats:
            total_before += stats['before']
            total_after += stats['after']
            total_filtered += stats['filtered']
            total_merged += stats['merged']

    print(f"\n{'=' * 60}")
    print("CLEANING SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Total rows: {total_before} → {total_after}")
    print(f"  Filtered (bad content): {total_filtered}")
    print(f"  Merged  (duplicates):   {total_merged}")
    pct = (1 - total_after / total_before) * 100 if total_before else 0
    print(f"  Overall reduction: {pct:.1f}%")


def main():
    parser = argparse.ArgumentParser(description="Batch OCR for all videos in kaggle_output")
    parser.add_argument("--kaggle-output", type=Path, default=INPUT_DIR,
                        help="Input directory (TXTImages base) - each subdir = one video")
    parser.add_argument("--out-dir", type=Path, default=OUTPUT_BASE_DIR,
                        help="Output directory for CSV files")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Batch size for OCR processing (default: 8)")
    parser.add_argument("--num-workers", type=int, default=NUM_WORKERS,
                        help="Number of worker threads for parallel image loading (default: 4)")
    parser.add_argument("--force", action="store_true",
                        help="Re-run OCR even if CSV exists")
    parser.add_argument("--device", type=str, default="cuda:0",
                        help="TORCH_DEVICE (e.g. cuda:0)")
    parser.add_argument("--dtype", type=str, default="bfloat16",
                        help="TORCH_DTYPE (e.g. bfloat16, float16, float32)")
    parser.add_argument("--reverse", default=True,
                        help="Process videos in reverse order (useful for multi-GPU setup)")
    args = parser.parse_args()
    
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("BATCH OCR FOR ALL VIDEOS")
    print("=" * 60)

    # Load progress cũ
    prev = load_ocr_progress(args.out_dir)
    already_done: set = set()
    completed_videos: list = []
    failed_videos: list = []
    video_steps: dict = {}
    if prev:
        completed_videos = list(prev.get("completed_videos", []))
        video_steps = dict(prev.get("video_steps", {}))
        already_done = set(completed_videos)
        partial = {k: v for k, v in video_steps.items()
                   if k not in already_done and any(v.values())}
        print(f"\n📋 Tìm thấy tiến độ cũ:")
        print(f"   - Hoàn tất: {len(already_done)} video")
        if partial:
            print(f"   - Resume từng bước: {len(partial)} video chưa xong")
        print(f"   - Bỏ qua {len(already_done)} video đã hoàn tất")

    # Find all video dirs
    txt_dirs = find_all_txtimage_dirs(args.kaggle_output)

    # Reverse order if needed (for multi-GPU setup)
    if args.reverse:
        txt_dirs.reverse()
        print(f"\n🔄 Reversed order mode enabled (runs from bottom to top)")

    print(f"\nFound {len(txt_dirs)} TXTImages (video) directories")

    if not txt_dirs:
        print("No TXTImages directories found. Exiting.")
        return

    # Lọc video chưa xong
    txt_dirs_todo = [d for d in txt_dirs if get_video_name(d) not in already_done]

    # Show videos to process
    print(f"\nVideos to process ({len(txt_dirs_todo)}/{len(txt_dirs)}):")
    for i, txt_dir in enumerate(txt_dirs_todo, 1):
        vn = get_video_name(txt_dir)
        prior = video_steps.get(vn, {})
        tag = " (ocr✓)" if prior.get("ocr") else ""
        print(f"  {i:3d}. {vn}{tag}")

    print(f"\nOutput directory: {args.out_dir}")
    print(f"Progress directory: {OCR_PROGRESS_DIR}")

    # Load model
    print("\nLoading model...")
    model = my_load_model(device=args.device, dtype=args.dtype)
    import torch
    model = torch.compile(model)
    print("✅ torch.compile enabled")

    # Process each video với per-step progress
    for txt_dir in txt_dirs_todo:
        video_name = get_video_name(txt_dir)
        prev_vp = load_video_progress(video_name)
        steps = dict(prev_vp["steps"]) if prev_vp else {}
        extra = {}

        # Bước 1: OCR
        if not steps.get("ocr") or args.force:
            try:
                ok = ocr_single_video(
                    txt_dir, model, video_name, args.out_dir, args.batch_size,
                    force=args.force, num_workers=args.num_workers,
                )
                steps["ocr"] = bool(ok)
            except KeyboardInterrupt:
                print("\n⚠️  Interrupted by user")
                video_steps[video_name] = steps
                save_video_progress(video_name, steps)
                save_ocr_progress(args.out_dir, completed_videos, failed_videos, video_steps)
                break
            except Exception as e:
                print(f"❌ Error OCR {video_name}: {e}")
                import traceback
                traceback.print_exc()
                steps["ocr"] = False
        else:
            print(f"⏭️  [{video_name}] OCR đã xong trước đó, bỏ qua")

        # Bước 2: Cleaning (chỉ nếu OCR thành công)
        if steps.get("ocr") and (not steps.get("clean") or args.force):
            output_csv = args.out_dir / f"{video_name}.csv"
            if output_csv.exists():
                stats = clean_ocr_csv(output_csv)
                steps["clean"] = stats is not None
                if stats:
                    extra["clean_stats"] = stats
            else:
                steps["clean"] = False
        elif steps.get("ocr") and steps.get("clean"):
            print(f"⏭️  [{video_name}] Cleaning đã xong trước đó, bỏ qua")

        # Lưu per-video JSON
        save_video_progress(video_name, steps, extra)

        # Cập nhật danh sách tổng
        video_steps[video_name] = steps
        all_ok = steps.get("ocr") and steps.get("clean")
        if all_ok:
            if video_name not in completed_videos:
                completed_videos.append(video_name)
            status = "✅ HOÀN TẤT"
        else:
            if video_name not in failed_videos:
                failed_videos.append(video_name)
            status = f"⚠️  CHƯA XONG (ocr={steps.get('ocr')}, clean={steps.get('clean')})"
        print(f"   [{video_name}] {status}")

        save_ocr_progress(args.out_dir, completed_videos, failed_videos, video_steps)

    print("\n" + "=" * 60)
    print("ALL DONE!")
    print(f"  ✅ Hoàn tất: {len(completed_videos)} videos")
    print(f"  ❌ Lỗi/chưa xong: {len(failed_videos)} videos")
    print(f"  📁 Progress: {OCR_PROGRESS_DIR}")
    print("=" * 60)

if __name__ == "__main__":
    main()

