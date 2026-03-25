#!/usr/bin/env python3
"""
Đọc file CSV có cột vietnamese_translation, gom từng batch câu vào một prompt,
thay vì gọi Gemini thì ghi toàn bộ prompt ra các file .txt để dùng thủ công.

Sử dụng:
  python generate_prompts_eng_vie.py                # dùng đường dẫn mặc định
  python generate_prompts_eng_vie.py input.csv out_dir_prompts
"""

import csv
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

# ===== Config =====
DATE_TAG = "22_03_2026"
INPUT_CSV = Path(f"/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/train_{DATE_TAG}.csv")
DEFAULT_PROMPTS_DIR = Path(f"/home/uet/cuongdam/S2T/Bahnar_data/viet_to_en_prompts/prompts_{DATE_TAG}")
DEFAULT_JSON_STUBS_DIR = Path(
    f"/home/uet/cuongdam/S2T/Bahnar_data/viet_to_en_jsons/Translate_{DATE_TAG}"
)

AUDIO_PATH_COL = "Audio_path"
VIET_COL = "Tiếng Việt"
EN_COL = "Tiếng Anh"

CHUNK_SIZE = 200

TRANSLATE_SYSTEM_PROMPT = (
    "You are a translator. Translate each Vietnamese sentence below into English.\n"
    "Rules: translate literally (sát nghĩa); do not rephrase. Keep the same tone (formal/news).\n"
    "Input format: one line per sentence: <id>: <Vietnamese text>\n"
    "Output: a single JSON object only. Keys are the ids as strings (e.g. \"0\", \"1\"). Values are the English translations.\n"
    "Example output:\n"
    "{\n"
    "    \"0\": \"Hello.\",\n"
    "    \"1\": \"Good morning.\"\n"
    "}\n"
    "Do not output anything except the JSON object (no markdown, no explanation).\n"
    "\n"
    "---\n"
)


def _parse_video_and_id(audio_path: str) -> Optional[tuple]:
    """Từ .../1-11-ts-bana_0.flac -> (video_name, segment_id). Trả về None nếu không parse được."""
    stem = Path(audio_path).stem
    if "_" not in stem:
        return None
    video_name, id_str = stem.rsplit("_", 1)
    try:
        seg_id = int(id_str)
    except ValueError:
        return None
    return (video_name, seg_id)


def _sanitize_raw_label(label: str) -> str:
    """Tên file an toàn: bỏ [ ] : khoảng trắng."""
    return re.sub(r'[\s\[\]:]+', "_", label).strip("_") or "unknown"


def build_prompt(batch: List[tuple]) -> str:
    """batch = [(segment_id, vietnamese_text), ...]. Id trong prompt = segment_id trong file."""
    body_lines = [f"{seg_id}: {(viet or '').strip().replace(chr(10), ' ')}" for seg_id, viet in batch]
    return TRANSLATE_SYSTEM_PROMPT + "\n".join(body_lines) + "\n---\nOutput (only the JSON object, nothing else):"


def write_empty_json_stubs_for_videos(by_video: Dict[str, List[tuple]], json_dir: Path) -> int:
    """Một file .json rỗng ({}) cho mỗi video (key trong by_video), tên file = tên video đã sanitize."""
    json_dir.mkdir(parents=True, exist_ok=True)
    count = 0
    for video_name in sorted(by_video.keys()):
        safe = _sanitize_raw_label(video_name)
        json_path = json_dir / f"{safe}.json"
        with open(json_path, "w", encoding="utf-8") as f:
            f.write("{}\n")
        count += 1
        print(f"Wrote empty JSON stub: {json_path.name}")
    return count


def main() -> None:
    if len(sys.argv) >= 2:
        input_path = Path(sys.argv[1])
    else:
        input_path = INPUT_CSV

    if len(sys.argv) >= 3:
        out_dir = Path(sys.argv[2])
    else:
        out_dir = DEFAULT_PROMPTS_DIR

    if not input_path.exists():
        print(f"File not found: {input_path}")
        return

    with open(input_path, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if VIET_COL not in fieldnames or AUDIO_PATH_COL not in fieldnames:
        print(f"CSV must have columns '{AUDIO_PATH_COL}' and '{VIET_COL}'")
        return

    # Gom theo từng file (video): video_name -> [(row_index, segment_id, viet), ...]
    by_video: Dict[str, List[tuple]] = {}
    for i, row in enumerate(rows):
        path = row.get(AUDIO_PATH_COL) or ""
        parsed = _parse_video_and_id(path)
        if parsed is None:
            by_video.setdefault(f"_row_{i}", []).append((i, i, row.get(VIET_COL) or ""))
            continue
        video_name, seg_id = parsed
        by_video.setdefault(video_name, []).append((i, seg_id, row.get(VIET_COL) or ""))

    out_dir.mkdir(parents=True, exist_ok=True)

    json_stub_count = write_empty_json_stubs_for_videos(by_video, DEFAULT_JSON_STUBS_DIR)
    print(f"Empty JSON stubs: {json_stub_count} files in {DEFAULT_JSON_STUBS_DIR}")

    file_count = 0
    for video_name, items in sorted(by_video.items()):
        items_sorted = sorted(items, key=lambda x: x[1])
        for chunk_start in range(0, len(items_sorted), CHUNK_SIZE):
            chunk = items_sorted[chunk_start : chunk_start + CHUNK_SIZE]
            batch_for_prompt = [(seg_id, viet) for _, seg_id, viet in chunk]
            prompt = build_prompt(batch_for_prompt)

            label = f"{video_name}[{chunk_start}:{chunk_start + len(chunk)}]"
            safe_label = _sanitize_raw_label(label)
            txt_path = out_dir / f"{safe_label}.txt"

            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(prompt)

            file_count += 1
            print(f"Wrote prompt: {txt_path.name}")

    print(f"Done. Wrote {file_count} prompt txt files to {out_dir}")


if __name__ == "__main__":
    main()
