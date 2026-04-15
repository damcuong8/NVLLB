#!/usr/bin/env python3
"""
Đọc các file *_vad_asr.csv trong CSV_DIR, làm sạch (clean_df), cắt audio từng segment,
gộp tất cả thành một file Excel duy nhất với cột ID, Audio_path, Tiếng Bahnar, Tiếng Việt, Tiếng Anh.

ID = {video_name}_{row_index}  (0-based trong mỗi CSV gốc sau khi clean)

Sử dụng:
    python json_to_audio_csv.py
"""

import os
import subprocess
from pathlib import Path
from typing import Dict, Optional

import pandas as pd

# ===== Config =====
DATE_TAG = "03_03_2026"

BASE_DIR = Path(os.path.abspath(os.path.join(os.path.dirname(__file__))))
CSV_DIR = BASE_DIR / "VAD_ASR_results" / "Master" / f"vad_asr_output_{DATE_TAG}"
AUDIO_ROOT = BASE_DIR / "Raw_videos_data" / f"bahnar_processed_{DATE_TAG}"
OUTPUT_SEGMENTS_DIR = BASE_DIR / "final_dataset" / f"audio_segments_{DATE_TAG}"
# Audio_path trong CSV = đường dẫn tương đối tới thư mục chứa file này (OUTPUT_CSV.parent).
# Ví dụ OUTPUT_CSV = .../manifest_csv/train_....csv → ../audio_segments_<DATE>/file.flac
OUTPUT_CSV = BASE_DIR / "final_dataset" / f"train_{DATE_TAG}.csv"

SEGMENT_EXT = ".flac"
PAD_SECONDS = 0.032

COL_ID = "ID"
COL_AUDIO = "Audio_path"
COL_BA = "Tiếng Bahnar"
COL_VI = "Tiếng Việt"
COL_EN = "Tiếng Anh"


def find_all_audio_files(root: Path) -> Dict[str, Path]:
    """Quét recursive tất cả file .flac/.m4a trong root. Trả về dict: stem -> đường dẫn tuyệt đối."""
    exts = (".flac", ".m4a")
    stem_to_path: Dict[str, Path] = {}
    for ext in exts:
        for path in root.rglob(f"*{ext}"):
            if not path.is_file():
                continue
            stem = path.stem
            if stem not in stem_to_path:
                stem_to_path[stem] = path.resolve()
    return stem_to_path


def find_audio_for_video(video_name: str, stem_to_path: Dict[str, Path]) -> Optional[Path]:
    """Tìm file audio khớp video_name (case-insensitive fallback)."""
    name = video_name.strip()
    if name in stem_to_path:
        return stem_to_path[name]
    lower = name.lower()
    for stem, path in stem_to_path.items():
        if stem.lower() == lower:
            return path
    return None


def cut_audio_segment(
    audio_path: Path,
    start_s: float,
    end_s: float,
    out_path: Path,
    pad_s: float = PAD_SECONDS,
) -> bool:
    """Cắt đoạn [start_s - pad_s, end_s + pad_s] từ audio_path, lưu FLAC 16kHz mono."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_clip = max(0.0, start_s - pad_s)
    duration = (end_s + pad_s) - start_clip
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i", str(audio_path),
        "-vn",
        "-sn",
        "-dn",
        "-map",
        "0:a:0",
        "-ss", str(start_clip),
        "-t", str(duration),
        "-c:a", "flac",
        "-ar", "16000",
        "-ac", "1",
        str(out_path),
    ]
    try:
        subprocess.run(args, check=True, capture_output=True, timeout=120)
        return True
    except subprocess.CalledProcessError as e:
        stderr = (e.stderr or b"").decode("utf-8", errors="replace").strip()
        stderr_preview = "\n".join(stderr.splitlines()[:25]) if stderr else "(no stderr)"
        print(f"  [FFmpeg error] {out_path.name}: returncode={e.returncode}\n{stderr_preview}")
        return False
    except (FileNotFoundError, subprocess.TimeoutExpired) as e:
        print(f"  [FFmpeg error] {out_path.name}: {e}")
        return False


def clean_df(df: pd.DataFrame) -> tuple[pd.DataFrame, int, int]:
    """
    Làm sạch DataFrame:
      1. Xoá hàng cuối cùng
      2. Xoá các hàng có Translation null/rỗng và 1 hàng xóm hai bên
    """
    if df.empty:
        return df, 0, 0

    dropped_last = 1 if len(df) > 0 else 0
    df = df.iloc[:-1].copy()

    if df.empty:
        return df, dropped_last, 0

    positions = df.index.tolist()
    pos_set = set(positions)

    null_mask = df["Translation"].isna() | (df["Translation"].astype(str).str.strip() == "")
    null_positions = set(df.index[null_mask].tolist())

    drop_set: set = set(null_positions)
    for pos in null_positions:
        i = positions.index(pos)
        if i > 0:
            drop_set.add(positions[i - 1])
        if i < len(positions) - 1:
            drop_set.add(positions[i + 1])

    drop_set = drop_set & pos_set
    dropped_null_and_neighbors = len(drop_set)
    df = df.drop(index=list(drop_set)).reset_index(drop=True)

    return df, dropped_last, dropped_null_and_neighbors


def load_and_normalize_csv(path: Path) -> Optional[pd.DataFrame]:
    """Đọc CSV và chuẩn hoá cột start_s, end_s, Translation."""
    try:
        df = pd.read_csv(path)
    except Exception as e:
        print(f"[CSV ERROR] {path.name}: {e}")
        return None

    if "start_s" not in df.columns and "start" in df.columns:
        df["start_s"] = pd.to_numeric(df["start"], errors="coerce")
    else:
        df["start_s"] = pd.to_numeric(df.get("start_s"), errors="coerce")

    if "end_s" not in df.columns and "end" in df.columns:
        df["end_s"] = pd.to_numeric(df["end"], errors="coerce")
    else:
        df["end_s"] = pd.to_numeric(df.get("end_s"), errors="coerce")

    df = df.dropna(subset=["start_s", "end_s"])

    if "Translation" not in df.columns:
        df["Translation"] = ""
    if "transcript" not in df.columns:
        print(f"[SKIP] {path.name}: thiếu cột transcript")
        return None

    return df


def extract_video_name(csv_path: Path) -> str:
    """Lấy video_name từ tên file: {video_name}_vad_asr.csv → video_name."""
    name = csv_path.stem
    suffix = "_vad_asr"
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return name


def main():
    if not CSV_DIR.is_dir():
        print(f"CSV_DIR không tồn tại: {CSV_DIR}")
        return

    OUTPUT_SEGMENTS_DIR.mkdir(parents=True, exist_ok=True)

    print("Indexing audio files under", AUDIO_ROOT)
    stem_to_path = find_all_audio_files(AUDIO_ROOT)
    print(f"  Found {len(stem_to_path)} unique audio stems")

    csv_files = sorted(CSV_DIR.glob("*_vad_asr.csv"))
    if not csv_files:
        print(f"Không có *_vad_asr.csv trong {CSV_DIR}")
        return

    all_rows = []
    total_dropped_last = 0
    total_dropped_null = 0

    for csv_path in csv_files:
        video_name = extract_video_name(csv_path)
        safe_video = video_name.replace(" ", "_")

        audio_path = find_audio_for_video(video_name, stem_to_path)
        if audio_path is None:
            print(f"[SKIP] {csv_path.name}: không tìm thấy audio cho '{video_name}'")
            continue

        df = load_and_normalize_csv(csv_path)
        if df is None:
            continue

        original_len = len(df)
        df, dropped_last, dropped_null = clean_df(df)
        total_dropped_last += dropped_last
        total_dropped_null += dropped_null

        dropped_total = original_len - len(df)
        if dropped_total > 0:
            print(
                f"  [CLEAN] {csv_path.name}: bỏ {dropped_total} hàng "
                f"(cuối={dropped_last}, null+xóm={dropped_null})"
            )

        print(f"[CUT] {csv_path.name} ({len(df)} segments), audio={audio_path.name}", flush=True)
        cut_ok = 0
        cut_fail = 0

        for i, (_, row) in enumerate(df.iterrows()):
            ba = row.get("transcript")
            vi = row.get("Translation")
            if not isinstance(ba, str) or not ba.strip():
                continue
            if not isinstance(vi, str) or not vi.strip():
                continue

            start_s = float(row["start_s"])
            end_s = float(row["end_s"])

            seg_name = f"{safe_video}_{i}{SEGMENT_EXT}"
            out_path = OUTPUT_SEGMENTS_DIR / seg_name

            ok = cut_audio_segment(audio_path, start_s, end_s, out_path)
            if not ok:
                cut_fail += 1
                continue
            cut_ok += 1

            audio_rel = Path(
                os.path.relpath(out_path.resolve(), OUTPUT_CSV.parent.resolve())
            ).as_posix()

            all_rows.append({
                COL_ID: f"{safe_video}_{i}",
                COL_AUDIO: audio_rel,
                COL_BA: ba.strip(),
                COL_VI: vi.strip(),
                COL_EN: "",
            })
        print(f"[DONE] {csv_path.name}: cut_ok={cut_ok}, cut_fail={cut_fail}", flush=True)

    if not all_rows:
        print("Không có segment hợp lệ. Kiểm tra lại CSV và audio.")
        return

    out_df = pd.DataFrame(all_rows)
    before_dedup = len(out_df)
    out_df = out_df.drop_duplicates(subset=[COL_BA, COL_VI]).reset_index(drop=True)
    after_dedup = len(out_df)
    if before_dedup != after_dedup:
        print(f"[DEDUP] Bỏ {before_dedup - after_dedup} dòng trùng Bahnar+Việt")

    OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(OUTPUT_CSV, index=False)

    print(
        f"\n[CLEAN SUMMARY] dropped_last={total_dropped_last}, "
        f"dropped_null_and_neighbors={total_dropped_null}"
    )
    print(f"Done. Wrote {len(out_df)} rows to {OUTPUT_CSV}")
    print(f"Segments saved under {OUTPUT_SEGMENTS_DIR}")


if __name__ == "__main__":
    main()
