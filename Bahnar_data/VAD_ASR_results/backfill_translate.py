#!/usr/bin/env python3
"""
Backfill cột Translation trong CSV từ trường vietnamese_translation trong JSON align.

Nguồn (tự suy ra theo DATE_TAG):
- JSON: Bahnar_data/Align_result_json/Temp_results/align_<DATE_TAG>/<base>.json
- CSV:  Bahnar_data/VAD_ASR_results/Translate/vad_asr_output_merged_silence5s_tokens512_<DATE_TAG>/<base>_vad_asr.csv

Match bằng start/end thời gian:
- JSON:  item["start"], item["end"]
- CSV:   cột start_s, end_s (hoặc start, end nếu chưa có *_s)

Có log lỗi:
- Nếu segment nào thiếu/rỗng `vietnamese_translation` thì append vào:
  `.../VAD_ASR_results/Translate/.../missing_vietnamese_translation.log`

Sau khi backfill xong:
- Gom tất cả `*_vad_asr.csv` trong CSV_DIR thành 1 file train CSV (dedup theo cặp Bahnar-Việt)
  và lưu vào `Bahnar_data/T2TT_bdq-vie/bahnarvie_text/`
- Lọc dòng cuối trước khi gộp train (bật/tắt và ngưỡng ký tự: xem
  `AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION`, `AGGREGATE_TAIL_TRANSLATION_MIN_CHARS` ở đầu file):
  nếu Translation dòng cuối (chuỗi, sau strip) ngắn hơn ngưỡng thì bỏ qua dòng cuối đó.
  Lý do: các câu cuối ngắn thường là câu chào lặp lại (chỉ ảnh hưởng bước gộp, không sửa CSV gốc).
- Tên file output lấy theo tên folder CSV_DIR nhưng đổi `vad_asr_output` → `text`
  (ví dụ: `vad_asr_output_..._03_03_2026` → `text_..._03_03_2026.csv`)

Cách dùng:
    cd S2T/Bahnar_data
    python VAD_ASR_results/backfill_translate.py                    # quét toàn bộ
    python VAD_ASR_results/backfill_translate.py 162-BANA.json      # chỉ 1 file
"""

import argparse
import os
import json
from typing import Any, Dict, List

import pandas as pd

# ===================== CONFIG =====================
# Chỉ đổi mã ngày nếu cần
DATE_TAG = "yt_vtv5_14_03_2026"

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

JSON_DIR = os.path.join(BASE_DIR, "Align_result_json", "Translate_results", f"align_{DATE_TAG}")
CSV_DIR = os.path.join(
    BASE_DIR,
    "VAD_ASR_results",
    "Translate",
    f"vad_asr_output_merged_silence5.0s_tokens512_{DATE_TAG}",
)

# Nơi xuất file train text tổng hợp
TEXT_OUT_DIR = os.path.join(BASE_DIR, "T2TT_bdq-vie", "bahnarvie_text")

TRAIN_COL_BA = "Tiếng Bahnar"
TRAIN_COL_VI = "Tiếng Việt"
TRAIN_COL_EN = "Tiếng Anh"

# --- Gộp train: lọc dòng cuối (chỉ bước aggregate, không sửa CSV nguồn) ---
# Lý do: câu cuối ngắn thường là câu chào lặp lại.
AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION = False
AGGREGATE_TAIL_TRANSLATION_MIN_CHARS = 220


def _drop_last_row_if_translation_too_short(
    df: pd.DataFrame, *, min_chars: int, csv_basename: str
) -> pd.DataFrame:
    """
    Nếu dòng cuối có Translation là chuỗi và len(strip) < min_chars thì bỏ dòng cuối.
    """
    if len(df) == 0:
        return df
    vi = df.iloc[-1]["Translation"]
    if not isinstance(vi, str):
        return df
    text = vi.strip()
    if len(text) >= min_chars:
        return df
    print(
        f"[AGGREGATE FILTER] {csv_basename}: bỏ dòng cuối (Translation {len(text)} < {min_chars} ký tự)"
    )
    return df.iloc[:-1].reset_index(drop=True)


def load_csv_df(base: str) -> pd.DataFrame | None:
    """
    Từ base name (không .json), tìm file CSV tương ứng:
        <base>_vad_asr.csv hoặc <base.lower()>_vad_asr.csv
    Chuẩn hoá cột start_s, end_s.
    """
    candidates = [
        os.path.join(CSV_DIR, f"{base}_vad_asr.csv"),
        os.path.join(CSV_DIR, f"{base.lower()}_vad_asr.csv"),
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


def build_json_map(items: List[Dict[str, Any]]) -> Dict[tuple, str]:
    """
    Tạo map (start, end) -> vietnamese_translation từ JSON.
    Bao gồm cả các entry có vietnamese_translation rỗng/null để ghi đè toàn bộ.
    """
    mapping: Dict[tuple, str] = {}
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


def backfill_one(json_path: str):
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

    df = load_csv_df(base)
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
        # Lấy đúng path đã load
        out_candidates = [
            os.path.join(CSV_DIR, f"{base}_vad_asr.csv"),
            os.path.join(CSV_DIR, f"{base.lower()}_vad_asr.csv"),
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
        log_path = os.path.join(CSV_DIR, "missing_vietnamese_translation.log")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{name}] {len(empty_items)} segment(s) thiếu vietnamese_translation\n")
                for it in empty_items:
                    f.write(
                        f"  - id={it['id']} start={it['start']} end={it['end']}\n"
                    )
        except Exception as e:
            print(f"[LOG ERROR] không ghi được log {log_path}: {e}")


def build_text_output_path() -> str:
    """
    Tạo tên file output trong TEXT_OUT_DIR dựa theo tên folder CSV_DIR.
    Yêu cầu: giống pattern CSV_DIR nhưng thay 'vad_asr_output' -> 'text'.
    """
    folder_name = os.path.basename(os.path.normpath(CSV_DIR))
    if "vad_asr_output" in folder_name:
        out_name = folder_name.replace("vad_asr_output", "text")
    else:
        out_name = f"text_{folder_name}"
    return os.path.join(TEXT_OUT_DIR, f"{out_name}.csv")


def aggregate_csv_to_train_file(
    output_csv: str,
    *,
    drop_last_row_short_translation: bool = AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION,
    tail_translation_min_chars: int = AGGREGATE_TAIL_TRANSLATION_MIN_CHARS,
) -> dict:
    """
    Gom tất cả *_vad_asr.csv trong CSV_DIR thành một file train CSV:
      Tiếng Bahnar, Tiếng Việt, Tiếng Anh

    Map:
      - Bahnar  <- transcript
      - Việt    <- Translation  (đã backfill)
      - Anh     <- rỗng

    drop_last_row_short_translation / tail_translation_min_chars: mặc định lấy từ
      AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION và AGGREGATE_TAIL_TRANSLATION_MIN_CHARS.
    """
    if not os.path.isdir(CSV_DIR):
        raise ValueError(f"CSV_DIR không tồn tại: {CSV_DIR}")
    os.makedirs(TEXT_OUT_DIR, exist_ok=True)

    csv_files = sorted(
        [
            os.path.join(CSV_DIR, f)
            for f in os.listdir(CSV_DIR)
            if f.lower().endswith("_vad_asr.csv")
        ]
    )
    if not csv_files:
        print(f"[WARN] Không có *_vad_asr.csv trong {CSV_DIR}")
        return {"files": 0, "rows_written": 0}

    rows = []
    for path in csv_files:
        try:
            df = pd.read_csv(path)
        except Exception as e:
            print(f"[SKIP] đọc lỗi {os.path.basename(path)}: {e}")
            continue

        if "transcript" not in df.columns or "Translation" not in df.columns:
            print(
                f"[SKIP] {os.path.basename(path)} thiếu cột transcript/Translation "
                f"(cols={list(df.columns)})"
            )
            continue

        if drop_last_row_short_translation:
            df = _drop_last_row_if_translation_too_short(
                df,
                min_chars=tail_translation_min_chars,
                csv_basename=os.path.basename(path),
            )

        for _, r in df.iterrows():
            ba = r.get("transcript")
            vi = r.get("Translation")
            if not isinstance(ba, str) or not ba.strip():
                continue
            if not isinstance(vi, str) or not vi.strip():
                continue
            rows.append(
                {
                    TRAIN_COL_BA: ba.strip(),
                    TRAIN_COL_VI: vi.strip(),
                    TRAIN_COL_EN: "",
                }
            )

    if not rows:
        print("[WARN] Không có dòng hợp lệ (transcript + Translation) để ghi file train.")
        return {"files": len(csv_files), "rows_written": 0}

    out_df = pd.DataFrame(rows)
    # Dedup theo cặp Bahnar-Việt để tránh lặp
    out_df = out_df.drop_duplicates(subset=[TRAIN_COL_BA, TRAIN_COL_VI]).reset_index(drop=True)

    out_df.to_csv(output_csv, index=False)
    print(f"[OK] Wrote train CSV: {output_csv}  (rows={len(out_df)})")
    return {"files": len(csv_files), "rows_written": len(out_df)}


def main():
    parser = argparse.ArgumentParser(
        description="Backfill Translation trong *_vad_asr.csv từ JSON align, rồi gộp train CSV."
    )
    parser.add_argument(
        "json_file",
        nargs="?",
        default=None,
        help="Chỉ xử lý một file JSON (tên trong JSON_DIR hoặc đường dẫn tuyệt đối). Không gộp train.",
    )
    args = parser.parse_args()

    if not os.path.isdir(JSON_DIR):
        print(f"JSON dir not found: {JSON_DIR}")
        return

    # Nếu user chỉ định 1 file JSON
    if args.json_file:
        path = args.json_file
        if not os.path.isabs(path):
            path = os.path.join(JSON_DIR, path)
        if not os.path.exists(path):
            print(f"File not found: {path}")
            return
        backfill_one(path)
        return

    # Ngược lại: quét toàn bộ *.json trong JSON_DIR
    from glob import glob

    json_files = sorted(glob(os.path.join(JSON_DIR, "*.json")))
    if not json_files:
        print(f"No json files in {JSON_DIR}")
        return

    print(f"Found {len(json_files)} json files. Backfilling Translation from vietnamese_translation...")
    for path in json_files:
        backfill_one(path)

    # Sau khi backfill xong: gom toàn bộ CSV thành 1 file train text
    try:
        out_path = build_text_output_path()
        aggregate_csv_to_train_file(out_path)
    except Exception as e:
        print(f"[AGGREGATE ERROR] {e}")


if __name__ == "__main__":
    main()