#!/usr/bin/env python3
"""
Backfill cột Translation trong CSV từ trường vietnamese_translation trong JSON align (Master).

Nguồn (tự suy ra theo DATE_TAG):
- JSON: Bahnar_data/Align_result_json/Master_results/master_align_<DATE_TAG>/<base>.json
- CSV:  Bahnar_data/VAD_ASR_results/Master/vad_asr_output_<DATE_TAG>/<base>_vad_asr.csv

Match bằng start/end thời gian:
- JSON:  item["start"], item["end"]
- CSV:   cột start_s, end_s (hoặc start, end nếu chưa có *_s)

Có log lỗi:
- Nếu segment nào thiếu/rỗng `vietnamese_translation` thì append vào:
  `.../VAD_ASR_results/Master/.../missing_vietnamese_translation.log`

Cách dùng:
    cd S2T/Bahnar_data
    python VAD_ASR_results/backfill_master.py                                # quét toàn bộ
    python VAD_ASR_results/backfill_master.py --file 162-BANA.json           # chỉ 1 file (trong JSON_DIR)
    python VAD_ASR_results/backfill_master.py --date-tag 03_03_2026          # đổi ngày
    python VAD_ASR_results/backfill_master.py --json-dir /path/to/jsons      # override folder JSON
    python VAD_ASR_results/backfill_master.py --csv-dir /path/to/csvs        # override folder CSV
"""

from __future__ import annotations

import argparse
import os
import json
from glob import glob
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd

# ===================== CONFIG =====================
# Chỉ đổi mã ngày nếu cần
DATE_TAG = "07_02_2026"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

JSON_DIR = os.path.join(BASE_DIR, "Align_result_json", "Master_results", f"master_align_{DATE_TAG}")
CSV_DIR = os.path.join(
    BASE_DIR,
    "VAD_ASR_results",
    "Master",
    f"vad_asr_output_{DATE_TAG}",
)

def load_csv_df(base: str, csv_dir: str) -> pd.DataFrame | None:
    """
    Từ base name (không .json), tìm file CSV tương ứng:
        <base>_vad_asr.csv hoặc <base.lower()>_vad_asr.csv
    Chuẩn hoá cột start_s, end_s.
    """
    candidates = [
        os.path.join(csv_dir, f"{base}_vad_asr.csv"),
        os.path.join(csv_dir, f"{base.lower()}_vad_asr.csv"),
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[CSV ERROR] đọc {os.path.basename(path)}: {e}")
                return None

            # Chuẩn hoá cột thời gian
            if "start_s" not in df.columns and "start" in df.columns:
                df["start_s"] = pd.to_numeric(df["start"], errors="coerce")
            else:
                df["start_s"] = pd.to_numeric(df.get("start_s"), errors="coerce")

            if "end_s" not in df.columns and "end" in df.columns:
                df["end_s"] = pd.to_numeric(df["end"], errors="coerce")
            else:
                df["end_s"] = pd.to_numeric(df.get("end_s"), errors="coerce")

            df = df.dropna(subset=["start_s", "end_s"])

            # Đảm bảo có cột Translation
            if "Translation" not in df.columns:
                df["Translation"] = ""

            return df

    print(f"[CSV MISSING] không tìm thấy CSV cho base={base}")
    return None


def build_json_map(items: List[Dict[str, Any]]) -> Dict[Tuple[float, float], str]:
    """
    Tạo map (start, end) -> vietnamese_translation từ JSON.
    Bao gồm cả các entry có vietnamese_translation rỗng/null để ghi đè toàn bộ.
    """
    mapping: Dict[Tuple[float, float], str] = {}
    for it in items:
        if not isinstance(it, dict):
            continue
        try:
            start = float(it.get("start"))
            end = float(it.get("end"))
        except (TypeError, ValueError):
            continue

        vt = it.get("vietnamese_translation")
        mapping[(start, end)] = vt.strip() if isinstance(vt, str) else ""
    return mapping


def backfill_one(json_path: str, *, json_dir: str, csv_dir: str) -> None:
    name = os.path.basename(json_path)
    base, _ = os.path.splitext(name)

    # Đọc JSON
    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data: Any = json.load(f)
    except Exception as e:
        print(f"[SKIP] {name} (read/parse error: {e})")
        return

    if not isinstance(data, list):
        print(f"[SKIP] {name} (not a list JSON)")
        return

    # Log các segment thiếu vietnamese_translation (chỉ log khi có lỗi)
    empty_items = []
    for it in data:
        if not isinstance(it, dict):
            continue
        vt = it.get("vietnamese_translation")
        if not isinstance(vt, str) or not vt.strip():
            empty_items.append(
                {
                    "id": it.get("id"),
                    "start": it.get("start"),
                    "end": it.get("end"),
                }
            )

    mapping = build_json_map(data)
    if not mapping:
        print(f"[WARN] {name}: không có vietnamese_translation nào hợp lệ")
        return

    df = load_csv_df(base, csv_dir)
    if df is None:
        return

    # Áp dụng mapping: match EXACT start_s == start, end_s == end, luôn ghi đè
    matched_rows = 0
    total_rows = len(df)

    for idx, row in df.iterrows():
        try:
            key = (float(row["start_s"]), float(row["end_s"]))
        except (TypeError, ValueError):
            continue

        if key not in mapping:
            continue

        df.at[idx, "Translation"] = mapping[key]
        matched_rows += 1

    # Ghi đè CSV khi có ít nhất 1 dòng match
    if matched_rows > 0:
        out_candidates = [
            os.path.join(csv_dir, f"{base}_vad_asr.csv"),
            os.path.join(csv_dir, f"{base.lower()}_vad_asr.csv"),
        ]
        out_path = next((p for p in out_candidates if os.path.exists(p)), None)
        if out_path is None:
            print(f"[INTERNAL] mất path CSV cho base={base}")
            return

        try:
            df.to_csv(out_path, index=False)
        except Exception as e:
            print(f"[ERROR] ghi CSV {os.path.basename(out_path)}: {e}")
            return

    print(f"[DONE] {name}: {matched_rows} / {total_rows} dòng được ghi đè Translation")

    # Ghi log lỗi vào folder CSV_DIR nếu có đoạn vietnamese_translation rỗng
    if empty_items:
        log_path = os.path.join(csv_dir, "missing_vietnamese_translation.log")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{name}] {len(empty_items)} segment(s) thiếu vietnamese_translation\n")
                for it in empty_items:
                    f.write(
                        f"  - id={it['id']} start={it['start']} end={it['end']}\n"
                    )
        except Exception as e:
            print(f"[LOG ERROR] không ghi được log {log_path}: {e}")


def _build_default_json_dir(base_dir: str, date_tag: str) -> str:
    return os.path.join(base_dir, "Align_result_json", "Master_results", f"master_align_{date_tag}")


def _build_default_csv_dir(base_dir: str, date_tag: str) -> str:
    return os.path.join(base_dir, "VAD_ASR_results", "Master", f"vad_asr_output_{date_tag}")


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Backfill Translation in *_vad_asr.csv from Master align JSONs.")
    p.add_argument("--date-tag", default=DATE_TAG, help="Ví dụ: 07_02_2026 (dùng để suy ra json-dir/csv-dir nếu không set).")
    p.add_argument("--base-dir", default=BASE_DIR, help="Root folder Bahnar_data (mặc định tự suy ra).")
    p.add_argument("--json-dir", default=None, help="Override folder chứa JSON align (master_align_<DATE_TAG>).")
    p.add_argument("--csv-dir", default=None, help="Override folder chứa *_vad_asr.csv.")
    p.add_argument("--file", default=None, help="Chỉ backfill 1 file JSON (tên file trong json-dir hoặc đường dẫn tuyệt đối).")
    return p.parse_args()


def main() -> None:
    args = _parse_args()
    base_dir = args.base_dir
    date_tag = args.date_tag

    json_dir = args.json_dir or _build_default_json_dir(base_dir, date_tag)
    csv_dir = args.csv_dir or _build_default_csv_dir(base_dir, date_tag)

    if not os.path.isdir(json_dir):
        print(f"JSON dir not found: {json_dir}")
        return
    if not os.path.isdir(csv_dir):
        print(f"CSV dir not found: {csv_dir}")
        return

    # Nếu user chỉ định 1 file JSON
    if args.file:
        path = args.file
        if not os.path.isabs(path):
            path = os.path.join(json_dir, path)
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return
        backfill_one(path, json_dir=json_dir, csv_dir=csv_dir)
        return

    json_files = sorted(glob(os.path.join(json_dir, "*.json")))
    if not json_files:
        print(f"No json files in {json_dir}")
        return

    print(f"Found {len(json_files)} json files. Backfilling Translation from vietnamese_translation...")
    for path in json_files:
        backfill_one(path, json_dir=json_dir, csv_dir=csv_dir)


if __name__ == "__main__":
    main()
