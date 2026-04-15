import argparse
import glob
import glob
import glob
import glob
import os
import re
from pathlib import Path

import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATE_TAG = "22_03_2026"
DEFAULT_TYPE_PROMPT = "Translate"


def create_empty_result_jsons(asr_dir: str, result_dir: str):
    """
    Tạo sẵn các file JSON rỗng ([]) trong RESULT_DIR.
    Tên file = tên video (từ ASR): ví dụ Tong-hop-BAHNAR_2_3_2026_TL2954_new.json
    """
    asr_files = glob.glob(os.path.join(asr_dir, "*_vad_asr.csv"))
    created = 0
    for asr_path in asr_files:
        asr_filename = os.path.basename(asr_path)
        if not asr_filename.endswith("_vad_asr.csv"):
            continue
        base_name = asr_filename.replace("_vad_asr.csv", "")
        json_path = os.path.join(result_dir, f"{base_name}.json")
        with open(json_path, "w", encoding="utf-8") as f:
            f.write("[]")
        created += 1
    print(f"Created {created} empty JSON files in {result_dir}")
    return created

# Regex để parse start/end từ tên file OCR (dạng 0_00_25_480__0_00_27_079_...)
OCR_FILE_TIME_PATTERN = re.compile(r"(\d+)_(\d+)_(\d+)_(\d+)__(\d+)_(\d+)_(\d+)_(\d+)")


def parse_ocr_time_from_file_path(file_path):
    """
    Trích start_s, end_s (giây) từ cột 'file' của OCR mới.
    Ví dụ: .../0_00_25_480__0_00_27_079_....jpeg -> start_s=25.48, end_s=27.079
    Format: H_M_S_ms__H_M_S_ms
    """
    basename = os.path.basename(str(file_path))
    m = OCR_FILE_TIME_PATTERN.search(basename)
    if not m:
        return None, None
    h1, m1, s1, ms1, h2, m2, s2, ms2 = (int(x) for x in m.groups())
    start_s = h1 * 3600 + m1 * 60 + s1 + ms1 / 1000.0
    end_s = h2 * 3600 + m2 * 60 + s2 + ms2 / 1000.0
    return start_s, end_s

# Function to generate prompt
def generate_full_prompt(asr_df, ocr_df):
    """
    Tạo một prompt duy nhất chứa toàn bộ Timeline (dùng bản dịch tiếng Việt) và toàn bộ OCR lines.
    """
    # 1. Format toàn bộ Master Timeline (dùng bản dịch tiếng Việt)
    asr_text_block = ""
    for idx, row in asr_df.iterrows():
        try:
            start_s = float(row.get('start_s', 0))
            end_s = float(row.get('end_s', 0))
            
            # Thay transcript (Bahnar) bằng Translation (Tiếng Việt)
            machine_trans = str(row.get('Translation', "")).strip()
            if machine_trans.lower() == "nan": machine_trans = ""
            
            segment_index = row.get('segment_index', idx)

            asr_text_block += f"{segment_index} | {start_s}s-{end_s}s | {machine_trans}\n"
        except (ValueError, TypeError):
            continue
    
    # 2. Format toàn bộ OCR lines
    ocr_text_block = ""
    if ocr_df.empty:
        ocr_text_block = "(No subtitle detected)"
    else:
        for idx, row in ocr_df.iterrows():
            try:
                start_s = float(row.get('start_s', 0))
                end_s = float(row.get('end_s', 0))
                text = str(row.get('text', "")).strip()

                ocr_text_block += f"OCR_{idx} | {start_s}s-{end_s}s | {text}\n"
            except (ValueError, TypeError):
                continue
    
    # 3. Đóng gói vào template prompt cũ (chỉ sửa đoạn mô tả nguồn input)
    prompt = f"""You are a professional bilingual subtitle editor (Bahnar - Vietnamese).
    Your task is to synchronize the entire list of Vietnamese subtitles (from fragmented OCR sources) onto a standard timeline (derived from Machine Translation with existing timestamps) for a full-length video.

IMPORTANT PRINCIPLES:
1. **Global Context:** You are provided with the ENTIRE dataset. Look through from beginning to end to ensure narrative continuity.
2. **Alignment:** Rely on timestamps as a primary hint, but prioritize **Semantics** to decide which OCR Vietnamese sentence matches the Machine Translation sentence in the Master Timeline.
  - OCR and Master Timeline timestamps may deviate by a few seconds so we need to align the sentence base largely on the meaning of the sentence.
  - One Master Timeline segment may contain multiple merged OCR lines.
  - One OCR sentence may be cut across two Master Timeline segments (please break the sentence base on the meaning).
3. **Filtering:** Remove garbage OCR lines (names, titles, background text that is not dialogue) if they do not match the content of the Master Timeline.
  - **Overlapping Text Errors:** Sometimes dialogue text merges with background text (location names, person names) creating a chaotic string.
  - *Example:* "Chí Sí Mẹ bảo nó đi học mà nó không chịu đi. Lóng Mòp, Khoang, Tuy Phước, Bình Tuy."
  - *Handling:* Only extract the actual content ("Mẹ bảo nó đi học mà nó không chịu đi"), remove surrounding garbage words ("Chí Sí", "Lóng Mòp...").
4. **Consistency:** Output based on the Master Timeline list.
  - If a matching OCR is found: Fill in `vietnamese_translation` (always use the OCR text, but correct spelling/OCR errors if present).
  - If NOT found (due to missing OCR, ASR being noise/music...): Set `vietnamese_translation` to `""` (empty string).
  - Do not arbitrarily rewrite, summarize, or change the Vietnamese wording; only correct spelling.

Ví dụ:

=== INPUT: MASTER TIMELINE (Machine Translation) ===

(Format: ID | Start-End | Vietnamese Machine Trans)

0 | 30.50s-54.21s | Kính chào bà con và các bạn mời xem chương trình...

1 | 59.20s-90.30s | Tiếp tục chương trình kỳ họp thứ 10 quốc hội...

...

=== INPUT: OCR POOL (Raw Candidates) ===

(Format: ID | Start-End | Vietnamese OCR Text)

OCR_1 | 30.20s-31.48s | Kính chào bà con và các bạn!

OCR_2 | 31.48s-33.00s | Mời bà con và các bạn theo dõi...

=== OUTPUT REQUIREMENT (JSON List) ===

Return a full JSON array (Array of Objects), where each object corresponds exactly to one ID in the MASTER TIMELINE above.

Format:

[

  {{

    "id": 0,

    "start": 30.496,

    "end": 54.208,

    "vietnamese_translation": "Kính chào bà con và các bạn! Mời bà con và các bạn theo dõi chương trình..."

  }},

  {{

    "id": 1,

    ...

  }}

]

=== FULL DATASET (All {len(asr_df)} Master Segments + All {len(ocr_df)} OCR Lines) ===

--- INPUT: MASTER TIMELINE (Machine Translation) ---
{asr_text_block}

--- INPUT: OCR LINES (All Available Subtitles) ---
{ocr_text_block}
"""
    
    return prompt

def run_generate_prompts(
    asr_dir: str,
    ocr_dir: str,
    output_dir: str,
    result_dir: str,
) -> dict:
    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(result_dir, exist_ok=True)

    asr_files = glob.glob(os.path.join(asr_dir, "*_vad_asr.csv"))
    print(f"Found {len(asr_files)} ASR files.")

    # Tạo sẵn các file JSON rỗng theo tên video trong RESULT_DIR
    create_empty_result_jsons(asr_dir=asr_dir, result_dir=result_dir)

    count = 0
    skipped_missing_ocr = 0
    failed = 0

    for asr_path in asr_files:
        asr_filename = os.path.basename(asr_path)

        # OCR mới: file cùng tên base nhưng đuôi .csv (không _cleaned)
        # VD: Tong-hop-BAHNAR_2_2_2026_TL3005_new_vad_asr.csv -> Tong-hop-BAHNAR_2_2_2026_TL3005_new.csv
        if asr_filename.endswith("_vad_asr.csv"):
            ocr_filename = asr_filename.replace("_vad_asr.csv", ".csv")
        else:
            print(f"Skipping {asr_filename} (does not end with _vad_asr.csv)")
            continue

        ocr_path = os.path.join(ocr_dir, ocr_filename)
        if not os.path.exists(ocr_path):
            print(f"Warning: OCR file not found for {asr_filename} (Expected: {ocr_filename})")
            skipped_missing_ocr += 1
            continue

        try:
            try:
                asr_df = pd.read_csv(asr_path, on_bad_lines="skip")
                ocr_df = pd.read_csv(ocr_path, on_bad_lines="skip")
            except TypeError:
                asr_df = pd.read_csv(asr_path, error_bad_lines=False, warn_bad_lines=True)
                ocr_df = pd.read_csv(ocr_path, error_bad_lines=False, warn_bad_lines=True)

            # ASR: cần start_s, end_s, Translation
            asr_df = asr_df.dropna(subset=["start_s", "end_s", "Translation"])

            # OCR mới: cột file, text, raw_markdown. Timestamp lấy từ đường dẫn trong 'file'
            if "file" not in ocr_df.columns:
                print(f"Warning: OCR file {ocr_filename} has no 'file' column, skipping.")
                continue

            # Nội dung: dùng raw_markdown mặc định
            ocr_df["text"] = ocr_df["raw_markdown"].fillna("").astype(str).str.strip()
            start_ends = ocr_df["file"].map(parse_ocr_time_from_file_path)
            ocr_df["start_s"] = [se[0] for se in start_ends]
            ocr_df["end_s"] = [se[1] for se in start_ends]
            ocr_df = ocr_df.dropna(subset=["start_s", "end_s"])
            ocr_df = ocr_df[ocr_df["text"].astype(str).str.strip() != ""]

            # Check if ASR has start_s/end_s and convert to numeric
            if "start_s" not in asr_df.columns and "start" in asr_df.columns:
                asr_df["start_s"] = pd.to_numeric(asr_df["start"], errors="coerce")
                asr_df["end_s"] = pd.to_numeric(asr_df["end"], errors="coerce")
            else:
                asr_df["start_s"] = pd.to_numeric(asr_df["start_s"], errors="coerce")
                asr_df["end_s"] = pd.to_numeric(asr_df["end_s"], errors="coerce")
            asr_df = asr_df.dropna(subset=["start_s", "end_s"])

            # Generate prompt
            full_prompt = generate_full_prompt(asr_df, ocr_df)

            # Output filename
            base_name = asr_filename.replace("_vad_asr.csv", "")
            output_filename = f"prompt_{base_name}.txt"
            output_path = os.path.join(output_dir, output_filename)

            with open(output_path, "w", encoding="utf-8") as f:
                f.write(full_prompt)

            count += 1

        except Exception as e:
            print(f"Error processing {asr_filename}: {e}")
            failed += 1

    print(f"Done. Generated {count} prompt files in {output_dir}")
    return {
        "generated": count,
        "skipped_missing_ocr": skipped_missing_ocr,
        "failed": failed,
        "total_asr_files": len(asr_files),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Generate prompt files from ASR (with Translation) + OCR CSV files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--date-tag", default=DEFAULT_DATE_TAG, help="Mã ngày để tự dựng default path")
    parser.add_argument(
        "--type-prompt",
        default=DEFAULT_TYPE_PROMPT,
        choices=["Translate", "Master"],
        help="Nhánh dữ liệu VAD_ASR_results dùng để tạo prompt",
    )
    parser.add_argument("--asr-dir", default="", help="Thư mục ASR CSV; nếu để trống sẽ tự dựng theo date-tag/type-prompt")
    parser.add_argument("--ocr-dir", default="", help="Thư mục OCR CSV; nếu để trống sẽ tự dựng theo date-tag")
    parser.add_argument("--output-dir", default="", help="Thư mục output prompts; nếu để trống sẽ tự dựng")
    parser.add_argument("--result-dir", default="", help="Thư mục tạo JSON rỗng; nếu để trống sẽ tự dựng")
    args = parser.parse_args()

    date_tag = args.date_tag
    type_prompt = args.type_prompt

    asr_dir = args.asr_dir or str(
        BASE_DIR / f"VAD_ASR_results/{type_prompt}/vad_asr_output_merged_silence5.0s_tokens512_{date_tag}"
    )
    ocr_dir = args.ocr_dir or str(BASE_DIR / f"OCR_results/OCR_Vie_txt_{date_tag}")
    output_dir = args.output_dir or str(BASE_DIR / f"Prompts_{type_prompt}/{date_tag}")
    result_dir = args.result_dir or str(BASE_DIR / f"Align_result_json/{type_prompt}_results/align_{date_tag}")

    stats = run_generate_prompts(
        asr_dir=asr_dir,
        ocr_dir=ocr_dir,
        output_dir=output_dir,
        result_dir=result_dir,
    )
    print(f"Stats: {stats}")


if __name__ == "__main__":
    main()
