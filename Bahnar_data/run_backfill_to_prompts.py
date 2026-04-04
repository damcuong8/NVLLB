#!/usr/bin/env python3
"""
Pipeline chạy 3 bước theo thứ tự:
1) Backfill Translation từ Master align JSON vào Master *_vad_asr.csv
2) Cắt audio segment + tạo train_<DATE_TAG>.csv
3) Sinh prompt TXT dịch Việt -> Anh + tạo JSON stub rỗng theo video

Ví dụ:
    python run_backfill_to_prompts.py --date-tag 22_03_2026
    python run_backfill_to_prompts.py --base-dir /home/uet/cuongdam/S2T/Bahnar_data --date-tag 22_03_2026
    python run_backfill_to_prompts.py --date-tag 22_03_2026 --skip-step1
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
from glob import glob
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd


# ===================== Shared Config =====================
DEFAULT_DATE_TAG = "yt_vtv5_14_03_2026"
SEGMENT_EXT = ".flac"
PAD_SECONDS = 0.032
CHUNK_SIZE = 200

COL_ID = "ID"
COL_AUDIO = "Audio_path"
COL_BA = "Tiếng Bahnar"
COL_VI = "Tiếng Việt"
COL_EN = "Tiếng Anh"

# --- Gộp dataset (step 2): lọc dòng cuối theo độ dài Translation ---
AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION = False
AGGREGATE_TAIL_TRANSLATION_MIN_CHARS = 220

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


def build_paths(base_dir: Path, date_tag: str) -> Dict[str, Path]:
    return {
        "json_dir": base_dir / "Align_result_json" / "Master_results" / f"align_{date_tag}",
        "csv_dir": base_dir / "VAD_ASR_results" / "Master" / f"vad_asr_output_{date_tag}",
        "audio_root": base_dir / "Raw_videos_data" / f"bahnar_processed_{date_tag}",
        "output_segments_dir": base_dir / "final_dataset" / f"audio_segments_{date_tag}",
        "output_csv": base_dir / "final_dataset" / "manifest_csv" / f"train_{date_tag}.csv",
        "prompts_dir": base_dir / "viet_to_en_prompts" / f"prompts_{date_tag}",
        "json_stubs_dir": base_dir / "viet_to_en_jsons" / f"Translate_{date_tag}",
    }


# ===================== Step 1: backfill_master =====================
def load_csv_df(base: str, csv_dir: Path) -> Optional[pd.DataFrame]:
    candidates = [
        csv_dir / f"{base}_vad_asr.csv",
        csv_dir / f"{base.lower()}_vad_asr.csv",
    ]
    for path in candidates:
        if path.exists():
            try:
                df = pd.read_csv(path)
            except Exception as e:
                print(f"[CSV ERROR] đọc {path.name}: {e}")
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
            return df

    print(f"[CSV MISSING] không tìm thấy CSV cho base={base}")
    return None


def build_json_map(items: List[Dict[str, Any]]) -> Dict[Tuple[float, float], str]:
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


def backfill_one(json_path: Path, csv_dir: Path) -> None:
    name = json_path.name
    base = json_path.stem

    try:
        with open(json_path, "r", encoding="utf-8") as f:
            data: Any = json.load(f)
    except Exception as e:
        print(f"[SKIP] {name} (read/parse error: {e})")
        return

    if not isinstance(data, list):
        print(f"[SKIP] {name} (not a list JSON)")
        return

    empty_items = []
    for it in data:
        if not isinstance(it, dict):
            continue
        vt = it.get("vietnamese_translation")
        if not isinstance(vt, str) or not vt.strip():
            empty_items.append({"id": it.get("id"), "start": it.get("start"), "end": it.get("end")})

    mapping = build_json_map(data)
    if not mapping:
        print(f"[WARN] {name}: không có vietnamese_translation nào hợp lệ")
        return

    df = load_csv_df(base, csv_dir)
    if df is None:
        return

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

    if matched_rows > 0:
        out_candidates = [csv_dir / f"{base}_vad_asr.csv", csv_dir / f"{base.lower()}_vad_asr.csv"]
        out_path = next((p for p in out_candidates if p.exists()), None)
        if out_path is None:
            print(f"[INTERNAL] mất path CSV cho base={base}")
            return
        try:
            df.to_csv(out_path, index=False)
        except Exception as e:
            print(f"[ERROR] ghi CSV {out_path.name}: {e}")
            return

    print(f"[DONE] {name}: {matched_rows} / {total_rows} dòng được ghi đè Translation")

    if empty_items:
        log_path = csv_dir / "missing_vietnamese_translation.log"
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(f"[{name}] {len(empty_items)} segment(s) thiếu vietnamese_translation\n")
                for it in empty_items:
                    f.write(f"  - id={it['id']} start={it['start']} end={it['end']}\n")
        except Exception as e:
            print(f"[LOG ERROR] không ghi được log {log_path}: {e}")


def run_step1_backfill(json_dir: Path, csv_dir: Path) -> None:
    if not json_dir.is_dir():
        raise FileNotFoundError(f"JSON dir not found: {json_dir}")
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV dir not found: {csv_dir}")

    json_files = sorted(Path(p) for p in glob(str(json_dir / "*.json")))
    if not json_files:
        raise FileNotFoundError(f"No json files in {json_dir}")

    print(f"\n=== STEP 1: Backfill Translation ({len(json_files)} files) ===")
    for path in json_files:
        backfill_one(path, csv_dir=csv_dir)


# ===================== Step 2: json_to_audio_csv =====================
def find_all_audio_files(root: Path) -> Dict[str, Path]:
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
    name = video_name.strip()
    if name in stem_to_path:
        return stem_to_path[name]
    lower = name.lower()
    for stem, path in stem_to_path.items():
        if stem.lower() == lower:
            return path
    return None


def cut_audio_segment(audio_path: Path, start_s: float, end_s: float, out_path: Path, pad_s: float = PAD_SECONDS) -> bool:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    start_clip = max(0.0, start_s - pad_s)
    duration = (end_s + pad_s) - start_clip
    args = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(audio_path),
        "-vn",
        "-sn",
        "-dn",
        "-map",
        "0:a:0",
        "-ss",
        str(start_clip),
        "-t",
        str(duration),
        "-c:a",
        "flac",
        "-ar",
        "16000",
        "-ac",
        "1",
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


def clean_df(
    df: pd.DataFrame,
    *,
    csv_basename: str,
    drop_last_row_short_translation: bool = AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION,
    tail_translation_min_chars: int = AGGREGATE_TAIL_TRANSLATION_MIN_CHARS,
) -> tuple[pd.DataFrame, int, int]:
    if df.empty:
        return df, 0, 0

    dropped_last = 0
    if drop_last_row_short_translation:
        vi = df.iloc[-1].get("Translation")
        if isinstance(vi, str):
            text = vi.strip()
            if len(text) < tail_translation_min_chars:
                print(
                    f"  [CLEAN] {csv_basename}: bỏ dòng cuối "
                    f"(Translation {len(text)} < {tail_translation_min_chars} ký tự)"
                )
                df = df.iloc[:-1].copy()
                dropped_last = 1

    if df.empty:
        return df, dropped_last, 0

    positions = df.index.tolist()
    pos_set = set(positions)
    null_mask = df["Translation"].isna() | (df["Translation"].astype(str).str.strip() == "")
    null_positions = set(df.index[null_mask].tolist())

    drop_set = set(null_positions)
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
    name = csv_path.stem
    suffix = "_vad_asr"
    if name.endswith(suffix):
        return name[: -len(suffix)]
    return name


def run_step2_build_dataset(csv_dir: Path, audio_root: Path, output_segments_dir: Path, output_csv: Path) -> None:
    if not csv_dir.is_dir():
        raise FileNotFoundError(f"CSV_DIR không tồn tại: {csv_dir}")
    if not audio_root.is_dir():
        raise FileNotFoundError(f"AUDIO_ROOT không tồn tại: {audio_root}")

    output_segments_dir.mkdir(parents=True, exist_ok=True)
    print("\n=== STEP 2: Cut audio + build train CSV ===")
    print("Indexing audio files under", audio_root)
    stem_to_path = find_all_audio_files(audio_root)
    print(f"  Found {len(stem_to_path)} unique audio stems")

    csv_files = sorted(csv_dir.glob("*_vad_asr.csv"))
    if not csv_files:
        raise FileNotFoundError(f"Không có *_vad_asr.csv trong {csv_dir}")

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
        df, dropped_last, dropped_null = clean_df(
            df,
            csv_basename=csv_path.name,
            drop_last_row_short_translation=AGGREGATE_DROP_LAST_ROW_IF_SHORT_TRANSLATION,
            tail_translation_min_chars=AGGREGATE_TAIL_TRANSLATION_MIN_CHARS,
        )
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
            out_path = output_segments_dir / seg_name

            ok = cut_audio_segment(audio_path, start_s, end_s, out_path)
            if not ok:
                cut_fail += 1
                continue
            cut_ok += 1

            all_rows.append(
                {
                    COL_ID: f"{safe_video}_{i}",
                    COL_AUDIO: str(out_path.resolve()),
                    COL_BA: ba.strip(),
                    COL_VI: vi.strip(),
                    COL_EN: "",
                }
            )
        print(f"[DONE] {csv_path.name}: cut_ok={cut_ok}, cut_fail={cut_fail}", flush=True)

    if not all_rows:
        raise RuntimeError("Không có segment hợp lệ. Kiểm tra lại CSV và audio.")

    out_df = pd.DataFrame(all_rows)
    before_dedup = len(out_df)
    out_df = out_df.drop_duplicates(subset=[COL_BA, COL_VI]).reset_index(drop=True)
    after_dedup = len(out_df)
    if before_dedup != after_dedup:
        print(f"[DEDUP] Bỏ {before_dedup - after_dedup} dòng trùng Bahnar+Việt")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    out_df.to_csv(output_csv, index=False)

    print(
        f"\n[CLEAN SUMMARY] dropped_last={total_dropped_last}, "
        f"dropped_null_and_neighbors={total_dropped_null}"
    )
    print(f"Done. Wrote {len(out_df)} rows to {output_csv}")
    print(f"Segments saved under {output_segments_dir}")


# ===================== Step 3: generate_prompts_eng_vie =====================
def _parse_video_and_id(audio_path: str) -> Optional[Tuple[str, int]]:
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
    return re.sub(r"[\s\[\]:]+", "_", label).strip("_") or "unknown"


def build_prompt(batch: List[Tuple[int, str]]) -> str:
    body_lines = [f"{seg_id}: {(viet or '').strip().replace(chr(10), ' ')}" for seg_id, viet in batch]
    return TRANSLATE_SYSTEM_PROMPT + "\n".join(body_lines) + "\n---\nOutput (only the JSON object, nothing else):"


def write_empty_json_stubs_for_videos(by_video: Dict[str, List[Tuple[int, int, str]]], json_dir: Path) -> int:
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


def run_step3_generate_prompts(input_csv: Path, prompts_dir: Path, json_stubs_dir: Path) -> None:
    print("\n=== STEP 3: Generate prompts ===")
    if not input_csv.exists():
        raise FileNotFoundError(f"File not found: {input_csv}")

    with open(input_csv, "r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if COL_VI not in fieldnames or COL_AUDIO not in fieldnames:
        raise ValueError(f"CSV must have columns '{COL_AUDIO}' and '{COL_VI}'")

    by_video: Dict[str, List[Tuple[int, int, str]]] = {}
    for i, row in enumerate(rows):
        path = row.get(COL_AUDIO) or ""
        parsed = _parse_video_and_id(path)
        if parsed is None:
            by_video.setdefault(f"_row_{i}", []).append((i, i, row.get(COL_VI) or ""))
            continue
        video_name, seg_id = parsed
        by_video.setdefault(video_name, []).append((i, seg_id, row.get(COL_VI) or ""))

    prompts_dir.mkdir(parents=True, exist_ok=True)
    json_stub_count = write_empty_json_stubs_for_videos(by_video, json_stubs_dir)
    print(f"Empty JSON stubs: {json_stub_count} files in {json_stubs_dir}")

    file_count = 0
    for video_name, items in sorted(by_video.items()):
        items_sorted = sorted(items, key=lambda x: x[1])
        for chunk_start in range(0, len(items_sorted), CHUNK_SIZE):
            chunk = items_sorted[chunk_start : chunk_start + CHUNK_SIZE]
            batch_for_prompt = [(seg_id, viet) for _, seg_id, viet in chunk]
            prompt = build_prompt(batch_for_prompt)

            label = f"{video_name}[{chunk_start}:{chunk_start + len(chunk)}]"
            safe_label = _sanitize_raw_label(label)
            txt_path = prompts_dir / f"{safe_label}.txt"
            with open(txt_path, "w", encoding="utf-8") as f:
                f.write(prompt)

            file_count += 1
            print(f"Wrote prompt: {txt_path.name}")

    print(f"Done. Wrote {file_count} prompt txt files to {prompts_dir}")


def parse_args() -> argparse.Namespace:
    default_base = Path(__file__).resolve().parent
    p = argparse.ArgumentParser(description="Run backfill -> dataset -> prompts in one command.")
    p.add_argument("--base-dir", type=Path, default=default_base, help="Bahnar_data root folder.")
    p.add_argument("--date-tag", default=DEFAULT_DATE_TAG, help="Ví dụ: 22_03_2026")
    p.add_argument("--skip-step1", action="store_true", help="Bỏ qua step 1 (backfill Translation).")
    p.add_argument("--skip-step2", action="store_true", help="Bỏ qua step 2 (cắt audio + tạo train CSV).")
    p.add_argument("--skip-step3", action="store_true", help="Bỏ qua step 3 (tạo prompt TXT + JSON stubs).")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    base_dir = args.base_dir.resolve()
    date_tag = args.date_tag
    paths = build_paths(base_dir, date_tag)
    run_step1 = not args.skip_step1
    run_step2 = not args.skip_step2
    run_step3 = not args.skip_step3

    print("Running unified pipeline with:")
    print(f"  base_dir: {base_dir}")
    print(f"  date_tag: {date_tag}")
    print(
        "  steps: "
        f"step1={'ON' if run_step1 else 'SKIP'}, "
        f"step2={'ON' if run_step2 else 'SKIP'}, "
        f"step3={'ON' if run_step3 else 'SKIP'}"
    )

    if not (run_step1 or run_step2 or run_step3):
        print("Không có step nào để chạy (bạn đã skip cả 3 step).")
        return

    if run_step1:
        run_step1_backfill(paths["json_dir"], paths["csv_dir"])

    if run_step2:
        run_step2_build_dataset(
            paths["csv_dir"],
            paths["audio_root"],
            paths["output_segments_dir"],
            paths["output_csv"],
        )

    if run_step3:
        run_step3_generate_prompts(
            paths["output_csv"],
            paths["prompts_dir"],
            paths["json_stubs_dir"],
        )

    print("\nAll steps completed successfully.")


if __name__ == "__main__":
    main()
