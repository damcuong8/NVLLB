
#!/usr/bin/env python3
"""
Script dịch toàn bộ file CSV trong một thư mục sử dụng model đã fine-tune.
Ghi đè trực tiếp lên file gốc (thêm cột Translation và output_raw).

Usage:
    # Cách 1: sửa biến cấu hình trong file, rồi chạy:
    python translate_transcript.py

    # Cách 2: override bằng CLI args:
    python translate_transcript.py --input-folder /path/to/folder --model-dir ./bahnar_viet_t2t/checkpoint-6430
"""

import argparse
import sys
from pathlib import Path
import pandas as pd

# Import class inference từ file inference.py cùng thư mục
try:
    from inference import BahnarVietnameseInference
except ImportError:
    # Nếu chạy script từ thư mục khác, cần thêm path
    sys.path.append(str(Path(__file__).parent))
    from inference import BahnarVietnameseInference


# =========================
# CẤU HÌNH (SỬA Ở ĐÂY)
# =========================
# Thư mục chứa các file .csv cần dịch. Có thể để "" và truyền qua --input-folder.
INPUT_FOLDER = "/home/uet/cuongdam/S2T/Bahnar_data/VAD_ASR_results/Master/vad_asr_output_07_02_2026"

# Checkpoint/model directory
MODEL_DIR = "/home/uet/cuongdam/S2T/Bahnar_data/T2TT_bdq-vie/bahnar_viet_t2t/checkpoint-1540"

# Tên cột nguồn chứa transcript cần dịch
SRC_COLUMN = "transcript"

# Batch size khi dịch
BATCH_SIZE = 16

# Max sequence length
MAX_SEQ_LENGTH = 32768

# Pattern file CSV trong thư mục
CSV_GLOB = "*.csv"

# True: luôn chạy model và ghi đè cột Translation (và file CSV).
# False: chỉ bỏ qua file khi đã có cột Translation và mọi dòng đều có bản dịch không rỗng.
OVERWRITE_TRANSLATION = True

TRANSLATION_COL = "Translation"

# Số beams cho beam search (mặc định: 1 = greedy)
NUM_BEAMS = 5


def _csv_translation_complete(csv_file: Path) -> bool:
    """
    True khi CSV có header cột Translation và không có dòng nào để trống/NaN/chỉ whitespace.
    File 0 dòng dữ liệu → False (cần chạy lại).
    """
    try:
        # skip_blank_lines=False: giữ dòng chỉ có whitespace (mặc định True sẽ nuốt mất dòng đó).
        df = pd.read_csv(
            csv_file,
            usecols=[TRANSLATION_COL],
            skip_blank_lines=False,
        )
    except (ValueError, pd.errors.ParserError, TypeError):
        return False
    if df.empty:
        return False
    col = df[TRANSLATION_COL]
    is_na = col.isna()
    is_blank_str = col.map(lambda x: isinstance(x, str) and not x.strip())
    return not (is_na | is_blank_str).any()


def run_translate(
    input_folder: str,
    num_beams: int = NUM_BEAMS,
    model_dir: str = MODEL_DIR,
    src_column: str = SRC_COLUMN,
    batch_size: int = BATCH_SIZE,
    max_seq_length: int = MAX_SEQ_LENGTH,
    cache_dir: str | None = None,
    overwrite_translation: bool = OVERWRITE_TRANSLATION,
) -> dict:
    """
    Dịch toàn bộ file CSV trong thư mục, thêm cột Translation vào mỗi file (ghi đè file gốc).

    Args:
        input_folder: Thư mục chứa các file CSV cần dịch.
        model_dir: Thư mục chứa checkpoint model đã fine-tune.
        src_column: Tên cột chứa transcript Bahnar cần dịch.
        batch_size: Batch size khi chạy inference.
        max_seq_length: Độ dài sequence tối đa.
        overwrite_translation: Nếu False, chỉ bỏ qua khi đã có cột Translation và mọi dòng
            đều có giá trị không rỗng; thiếu cột hoặc có ô trống thì vẫn dịch lại.

    Returns:
        dict với keys: success_count, error_count, skipped_count.
    """
    input_path = Path(input_folder)
    if not input_path.exists() or not input_path.is_dir():
        print(f"❌ Error: Thư mục không tồn tại: {input_folder}")
        return {"success_count": 0, "error_count": 0, "skipped_count": 0}

    csv_files = sorted(input_path.glob(CSV_GLOB))
    if not csv_files:
        print(f"⚠️  Không tìm thấy file CSV nào trong: {input_folder}")
        return {"success_count": 0, "error_count": 0, "skipped_count": 0}

    print(f"📂 Tìm thấy {len(csv_files)} file CSV trong {input_folder}")

    print("\n" + "="*50)
    print("🚀 LOADING MODEL...")
    print("="*50)

    inferencer = BahnarVietnameseInference(
        model_dir=model_dir,
        max_seq_length=max_seq_length,
        cache_dir=cache_dir,
    )
    inferencer.load_model()

    print("\n" + "="*50)
    print("🔄 BẮT ĐẦU DỊCH BATCH...")
    print("="*50)

    success_count = 0
    error_count = 0
    skipped_count = 0

    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] 📄 Processing: {csv_file.name}")

        if not overwrite_translation:
            try:
                complete = _csv_translation_complete(csv_file)
            except Exception as e:
                print(f"❌ Không đọc được file {csv_file.name} để kiểm tra Translation: {e}")
                error_count += 1
                continue
            if complete:
                print(
                    f"⏭️  Bỏ qua {csv_file.name} "
                    f"(cột {TRANSLATION_COL} đủ, không có dòng rỗng)"
                )
                skipped_count += 1
                continue
            print(f"   ↳ Dịch lại: thiếu cột {TRANSLATION_COL} hoặc còn dòng rỗng")

        try:
            inferencer.translate_csv(
                input_csv=str(csv_file),
                output_csv=str(csv_file),
                src_column=src_column,
                batch_size=batch_size,
                num_beams=num_beams,
            )
            success_count += 1
        except Exception as e:
            print(f"❌ Lỗi khi xử lý file {csv_file.name}: {str(e)}")
            error_count += 1
            continue

    print("\n" + "="*50)
    print("🎉 HOÀN TẤT!")
    print(f"✅ Thành công: {success_count} files")
    if skipped_count > 0:
        print(f"⏭️  Bỏ qua (giữ bản dịch cũ): {skipped_count} files")
    if error_count > 0:
        print(f"❌ Thất bại: {error_count} files")
    print("="*50)

    return {
        "success_count": success_count,
        "error_count": error_count,
        "skipped_count": skipped_count,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Dịch toàn bộ file CSV trong thư mục (ghi đè file gốc)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input-folder", type=str, default=INPUT_FOLDER,
                        help="Thư mục chứa các file CSV cần dịch")
    parser.add_argument("--model-dir", type=str, default=MODEL_DIR,
                        help="Thư mục chứa model đã fine-tune")
    parser.add_argument("--src-column", type=str, default=SRC_COLUMN,
                        help="Tên cột chứa text cần dịch trong CSV")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE,
                        help="Batch size khi dịch")
    parser.add_argument("--max-seq-length", type=int, default=MAX_SEQ_LENGTH,
                        help="Độ dài sequence tối đa")
    parser.add_argument(
        "--cache-dir",
        type=str,
        default="",
        help="HuggingFace cache dir (HF_HOME/TRANSFORMERS_CACHE). Nếu để trống sẽ dùng mặc định trong inference.py",
    )
    parser.add_argument(
        "--overwrite-translation",
        action=argparse.BooleanOptionalAction,
        default=OVERWRITE_TRANSLATION,
        help=(
            "Ghi đè cột Translation mỗi lần chạy (mặc định: có). "
            "Dùng --no-overwrite-translation để chỉ bỏ qua file đã có Translation đầy đủ "
            "(mọi dòng không rỗng); thiếu cột hoặc có ô trống vẫn dịch lại."
        ),
    )

    args = parser.parse_args()

    if not args.input_folder:
        parser.error("--input-folder bị thiếu. Bạn có thể set biến INPUT_FOLDER trong file hoặc truyền qua CLI.")

    run_translate(
        input_folder=args.input_folder,
        model_dir=args.model_dir,
        src_column=args.src_column,
        batch_size=args.batch_size,
        max_seq_length=args.max_seq_length,
        cache_dir=(args.cache_dir or None),
        overwrite_translation=args.overwrite_translation,
    )


if __name__ == "__main__":
    main()
