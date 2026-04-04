#!/usr/bin/env python3
"""
Merge English translations from JSON files into the CSV dataset.

Each JSON file in TRANSLATE_DIR is named {video_name}.json and contains
a dict mapping string segment IDs to English translations, e.g.:
  {"0": "Hello.", "1": "Good morning."}

Each CSV row has an Audio_path whose stem is {video_name}_{seg_id}.
The script fills the 'Tiếng Anh' column by looking up translations[video_name][seg_id].

Usage:
  python merge_translations.py              # use defaults below
  python merge_translations.py input.csv translate_dir
"""

import csv
import json
import sys
from difflib import SequenceMatcher
from itertools import combinations
from pathlib import Path

# ===== Config =====
DATE_TAG = "yt_vtv5_14_03_2026"
INPUT_CSV = Path(f"/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/manifest_csv/train_{DATE_TAG}.csv")
TRANSLATE_DIR = Path(f"/home/uet/cuongdam/S2T/Bahnar_data/viet_to_en_jsons/Translate_{DATE_TAG}")
OUTPUT_CSV = INPUT_CSV  # ghi đè lại file gốc

AUDIO_PATH_COL = "Audio_path"
EN_COL = "Tiếng Anh"

FUZZY_CONTENT_THRESHOLD = 0.85  # cảnh báo nếu nội dung 2 file giống nhau >= ngưỡng này


def canonical_video_name(name: str) -> str:
    """
    Normalize video name để map ổn định giữa CSV và JSON.
    Một số nguồn dùng [TIẾNG_BA_NA], nguồn khác đã đổi [] -> _.
    """
    return name.replace("[", "_").replace("]", "_")


def load_translations(translate_dir: Path) -> dict[str, dict[str, str]]:
    """Load all JSON files. Returns {video_name: {seg_id_str: translation}}."""
    cache: dict[str, dict[str, str]] = {}
    for json_file in sorted(translate_dir.glob("*.json")):
        try:
            data = json.loads(json_file.read_text(encoding="utf-8"))
        except Exception as e:
            print(f"  [WARN] Could not load {json_file.name}: {e}")
            continue
        if isinstance(data, dict):
            cache[json_file.stem] = data
    return cache


def check_json_duplicates(translations: dict[str, dict[str, str]]) -> None:
    """
    So sánh từng cặp JSON với nhau:
    1. Nếu số key bằng nhau -> tiếp tục kiểm tra nội dung.
    2. Nếu nội dung (các value ghép lại) có fuzzy ratio >= FUZZY_CONTENT_THRESHOLD
       -> in cảnh báo copy nhầm.
    """
    print("\n" + "=" * 60)
    print("Duplicate check (so sánh từng cặp JSON files)")
    print("=" * 60)

    names = sorted(translations.keys())
    # Gom các file theo số key để chỉ so sánh trong cùng nhóm
    by_count: dict[int, list[str]] = {}
    for name in names:
        n = len(translations[name])
        by_count.setdefault(n, []).append(name)

    warned = 0
    for count, group in sorted(by_count.items()):
        if len(group) < 2:
            continue
        for a, b in combinations(group, 2):
            # Ghép toàn bộ values theo thứ tự key để so sánh
            text_a = " ".join(translations[a].get(str(k), "") for k in range(count))
            text_b = " ".join(translations[b].get(str(k), "") for k in range(count))
            ratio = SequenceMatcher(None, text_a, text_b).ratio()
            if ratio >= FUZZY_CONTENT_THRESHOLD:
                print(
                    f"  [WARN] Nội dung giống nhau {ratio:.1%} (cùng {count} keys)\n"
                    f"         {a}.json\n"
                    f"         {b}.json"
                )
                warned += 1

    if warned == 0:
        print("  OK - Không phát hiện file nào bị copy nhầm.")
    else:
        print(f"\n  Tổng cảnh báo: {warned} cặp")


def parse_audio_stem(audio_path: str) -> tuple[str, str] | tuple[None, None]:
    """
    '/path/to/TS-Bahnar-6h50-SANG-01-02-2026_new-1_0.flac'
      -> video_name = 'TS-Bahnar-6h50-SANG-01-02-2026_new-1'
         seg_id    = '0'
    """
    stem = Path(audio_path).stem  # drop extension
    idx = stem.rfind("_")
    if idx == -1:
        return None, None
    seg_id = stem[idx + 1 :]
    if not seg_id.isdigit():
        return None, None
    return stem[:idx], seg_id


def check_csv_json_count_mismatch(
    rows: list[dict[str, str]],
    translations: dict[str, dict[str, str]],
    translations_by_canonical: dict[str, dict[str, str]],
) -> list[str]:
    """
    Kiểm tra số dòng CSV theo từng video có bằng số key trong JSON tương ứng hay không.
    Trả về danh sách cảnh báo lỗi mismatch để in ra.
    """
    csv_counts: dict[str, int] = {}
    for row in rows:
        video_name, _ = parse_audio_stem(row.get(AUDIO_PATH_COL, ""))
        if video_name is None:
            continue
        csv_counts[video_name] = csv_counts.get(video_name, 0) + 1

    mismatches: list[str] = []
    for video_name in sorted(csv_counts):
        video_trans = translations.get(video_name)
        if video_trans is None:
            video_trans = translations_by_canonical.get(canonical_video_name(video_name))
        if video_trans is None:
            # Trường hợp không có JSON đã được báo ở mục Missing JSON
            continue
        csv_rows = csv_counts[video_name]
        json_keys = len(video_trans)
        if csv_rows != json_keys:
            mismatches.append(
                f"  [ERROR] Count mismatch '{video_name}': csv_rows={csv_rows}, json_keys={json_keys}"
            )
    return mismatches


def main() -> None:
    input_path = Path(sys.argv[1]) if len(sys.argv) >= 2 else INPUT_CSV
    translate_dir = Path(sys.argv[2]) if len(sys.argv) >= 3 else TRANSLATE_DIR
    output_path = input_path  # luôn ghi đè file gốc

    if not input_path.exists():
        print(f"CSV not found: {input_path}")
        return
    if not translate_dir.exists():
        print(f"Translation directory not found: {translate_dir}")
        return

    print(f"Loading translations from {translate_dir} ...")
    translations = load_translations(translate_dir)
    print(f"  Loaded {len(translations)} JSON files.")
    translations_by_canonical: dict[str, dict[str, str]] = {}
    canonical_conflicts = 0
    for original_name, data in translations.items():
        key = canonical_video_name(original_name)
        if key in translations_by_canonical and translations_by_canonical[key] is not data:
            canonical_conflicts += 1
            print(
                f"  [WARN] Canonical name conflict: '{key}' "
                f"(from multiple JSON files, keeping first match)"
            )
            continue
        translations_by_canonical[key] = data

    check_json_duplicates(translations)
    if canonical_conflicts:
        print(f"  [WARN] Canonical conflicts: {canonical_conflicts}")

    with open(input_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if AUDIO_PATH_COL not in fieldnames:
        print(f"Column '{AUDIO_PATH_COL}' not found in CSV.")
        return
    if EN_COL not in fieldnames:
        fieldnames.append(EN_COL)

    count_mismatch_rows = check_csv_json_count_mismatch(
        rows=rows,
        translations=translations,
        translations_by_canonical=translations_by_canonical,
    )

    filled = skipped = 0
    missing_json_rows: list[str] = []
    missing_key_rows: list[str] = []

    for row in rows:
        if row.get(EN_COL, "").strip():
            skipped += 1
            continue

        audio_path = row[AUDIO_PATH_COL]
        video_name, seg_id = parse_audio_stem(audio_path)
        if video_name is None:
            missing_json_rows.append(f"  (unparseable) {audio_path}")
            continue

        video_trans = translations.get(video_name)
        if video_trans is None:
            video_trans = translations_by_canonical.get(canonical_video_name(video_name))
        if video_trans is None:
            missing_json_rows.append(f"  no JSON for video '{video_name}'  <- {Path(audio_path).name}")
            continue

        translation = video_trans.get(seg_id, "")
        if translation:
            row[EN_COL] = translation
            filled += 1
        else:
            missing_key_rows.append(
                f"  key '{seg_id}' not in {video_name}.json  <- {Path(audio_path).name}"
            )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    total = len(rows)
    print(f"\nResults ({total} rows):")
    print(f"  Filled          : {filled}")
    print(f"  Already present : {skipped}")
    print(f"  Missing JSON    : {len(missing_json_rows)}")
    print(f"  Missing key     : {len(missing_key_rows)}")
    print(f"  Count mismatch  : {len(count_mismatch_rows)}")

    if missing_json_rows:
        print("\n[Missing JSON]")
        print("\n".join(missing_json_rows))

    if missing_key_rows:
        print("\n[Missing key in JSON]")
        print("\n".join(missing_key_rows))

    if count_mismatch_rows:
        print("\n[CSV rows != JSON keys]")
        print("\n".join(count_mismatch_rows))

    print(f"\nOutput: {output_path}")


if __name__ == "__main__":
    main()
