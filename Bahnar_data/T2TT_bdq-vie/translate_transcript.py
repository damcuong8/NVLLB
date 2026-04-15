
#!/usr/bin/env python3
"""
Script dịch toàn bộ file CSV trong một thư mục sử dụng model đã fine-tune.
Ghi đè trực tiếp lên file gốc (thêm cột Translation và output_raw).

Tiến độ: ``logs/translate_progress.json`` trong thư mục CSV (chỉ tên file trong ``completed``).
Resume mặc định **auto bật** (bỏ qua file đã trong ``completed``). Tắt bằng
``--no-translate-progress-resume``.

Usage:
    # Cách 1: sửa biến cấu hình trong file, rồi chạy:
    python translate_transcript.py

    # Cách 2: override bằng CLI args:
    python translate_transcript.py --input-folder /path/to/folder --model-dir ./bahnar_viet_t2t/checkpoint-6430
"""

import argparse
import json
import sys
from datetime import datetime, timezone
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

# Số token tối đa sinh mỗi segment khi dịch (khác với max context của model).
MAX_NEW_TOKENS = 2048

# Pattern file CSV trong thư mục
CSV_GLOB = "*.csv"

# True: luôn chạy model và ghi đè cột Translation (và file CSV).
# False: chỉ bỏ qua file khi đã có cột Translation và mọi dòng đều có bản dịch không rỗng.
OVERWRITE_TRANSLATION = True

TRANSLATION_COL = "Translation"

# Số beams cho beam search (mặc định: 1 = greedy)
NUM_BEAMS = 1

TRANSLATE_PROGRESS_FILENAME = "translate_progress.json"


def _progress_basename(progress_filename: str | None) -> str:
    return progress_filename or TRANSLATE_PROGRESS_FILENAME


def _translate_progress_path(input_path: Path, progress_filename: str | None = None) -> Path:
    return input_path / "logs" / _progress_basename(progress_filename)


def _legacy_translate_progress_path(input_path: Path, progress_filename: str | None = None) -> Path:
    """File tiến độ cũ (thư mục gốc input), chỉ dùng để đọc khi chưa có logs/."""
    return input_path / _progress_basename(progress_filename)


def _completed_basename(entry: str) -> str:
    """Chuẩn hóa một mục completed (cũ có thể là absolute path) → chỉ tên file."""
    return Path(str(entry)).name


def _failed_matches_csv(failed_entry: dict, csv_basename: str) -> bool:
    """True nếu bản ghi failed thuộc file CSV có basename này (tương thích file/basename cũ)."""
    if failed_entry.get("basename") == csv_basename:
        return True
    return _completed_basename(str(failed_entry.get("file") or "")) == csv_basename


def _load_translate_progress(path: Path) -> tuple[set[str], list[dict]]:
    if not path.exists():
        return set(), []
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
        completed = {_completed_basename(str(p)) for p in (data.get("completed") or [])}
        failed = list(data.get("failed") or [])
        return completed, failed
    except (json.JSONDecodeError, OSError, TypeError):
        return set(), []


def _save_translate_progress(
    path: Path,
    *,
    completed: set[str],
    failed: list[dict],
    model_dir: str,
    input_folder: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "last_updated_at": datetime.now(timezone.utc).isoformat(),
        "input_folder": str(input_folder),
        "model_dir": model_dir,
        "completed": sorted(completed),
        "failed": failed,
        "completed_count": len(completed),
        "failed_count": len(failed),
    }
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)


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
    max_new_tokens: int = MAX_NEW_TOKENS,
    cache_dir: str | None = None,
    overwrite_translation: bool = OVERWRITE_TRANSLATION,
    resume_translate: bool | None = None,
    progress_filename: str | None = None,
) -> dict:
    """
    Dịch toàn bộ file CSV trong thư mục, thêm cột Translation vào mỗi file (ghi đè file gốc).

    Args:
        resume_translate: None = **auto (mặc định bật)** — đọc ``logs/<progress_filename>``
            (mặc định ``translate_progress.json``; hoặc file cũ cùng tên ở thư mục gốc nếu chưa có logs/),
            bỏ qua file đã ``completed``.
            False = tắt hoàn toàn. True = giống auto.
        progress_filename: Tên file JSON trong ``logs/`` (và legacy ở thư mục gốc). None = mặc định.

    Returns:
        dict: success_count, error_count, skipped_count, skipped_resume_count, progress_file.
    """
    input_path = Path(input_folder)
    pf_basename = _progress_basename(progress_filename)
    pf = str(_translate_progress_path(input_path, progress_filename))
    if not input_path.exists() or not input_path.is_dir():
        print(f"❌ Error: Thư mục không tồn tại: {input_folder}")
        return {
            "success_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "skipped_resume_count": 0,
            "progress_file": pf,
        }

    csv_files = sorted(input_path.glob(CSV_GLOB))
    if not csv_files:
        print(f"⚠️  Không tìm thấy file CSV nào trong: {input_folder}")
        return {
            "success_count": 0,
            "error_count": 0,
            "skipped_count": 0,
            "skipped_resume_count": 0,
            "progress_file": pf,
        }

    # Auto: resume theo progress JSON luôn bật trừ khi resume_translate=False
    use_progress_resume = True if resume_translate is None else bool(resume_translate)
    progress_path = _translate_progress_path(input_path, progress_filename)
    legacy_progress_path = _legacy_translate_progress_path(input_path, progress_filename)
    if use_progress_resume:
        if progress_path.exists():
            completed, failed = _load_translate_progress(progress_path)
        elif legacy_progress_path.exists():
            completed, failed = _load_translate_progress(legacy_progress_path)
        else:
            completed, failed = set(), []
        print(
            f"📌 logs/{pf_basename}: resume=ON (auto), "
            f"đã hoàn thành {len(completed)} file → {progress_path}"
        )
    else:
        completed, failed = set(), []
        print(f"📌 logs/{pf_basename}: resume=OFF → {progress_path}")

    print(f"📂 Tìm thấy {len(csv_files)} file CSV trong {input_folder}")

    print("\n" + "="*50)
    print("🚀 LOADING MODEL...")
    print("="*50)

    inferencer = BahnarVietnameseInference(model_dir=model_dir, cache_dir=cache_dir)
    inferencer.load_model()

    print("\n" + "="*50)
    print("🔄 BẮT ĐẦU DỊCH BATCH...")
    print("="*50)

    success_count = 0
    error_count = 0
    skipped_count = 0
    skipped_resume_count = 0

    def _persist_progress() -> None:
        _save_translate_progress(
            progress_path,
            completed=completed,
            failed=failed,
            model_dir=model_dir,
            input_folder=str(input_path.resolve()),
        )

    for i, csv_file in enumerate(csv_files, 1):
        print(f"\n[{i}/{len(csv_files)}] 📄 Processing: {csv_file.name}")
        csv_key = csv_file.name

        if use_progress_resume and csv_key in completed:
            print(f"⏭️  Resume: đã trong {pf_basename} — {csv_file.name}")
            skipped_resume_count += 1
            skipped_count += 1
            continue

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
                completed.add(csv_key)
                failed = [x for x in failed if not _failed_matches_csv(x, csv_key)]
                _persist_progress()
                continue
            print(f"   ↳ Dịch lại: thiếu cột {TRANSLATION_COL} hoặc còn dòng rỗng")

        try:
            inferencer.translate_csv(
                input_csv=str(csv_file),
                output_csv=str(csv_file),
                src_column=src_column,
                batch_size=batch_size,
                num_beams=num_beams,
                max_new_tokens=max_new_tokens,
            )
            success_count += 1
            completed.add(csv_key)
            failed = [x for x in failed if not _failed_matches_csv(x, csv_key)]
            _persist_progress()
        except Exception as e:
            print(f"❌ Lỗi khi xử lý file {csv_file.name}: {str(e)}")
            error_count += 1
            failed = [x for x in failed if not _failed_matches_csv(x, csv_key)]
            failed.append(
                {
                    "file": csv_key,
                    "basename": csv_key,
                    "error": str(e),
                    "at": datetime.now(timezone.utc).isoformat(),
                }
            )
            _persist_progress()
            continue

    print("\n" + "="*50)
    print("🎉 HOÀN TẤT!")
    print(f"✅ Thành công: {success_count} files")
    if skipped_resume_count > 0:
        print(f"⏭️  Bỏ qua (resume / {pf_basename}): {skipped_resume_count} files")
    other_skip = skipped_count - skipped_resume_count
    if other_skip > 0:
        print(f"⏭️  Bỏ qua (CSV đã đủ {TRANSLATION_COL}): {other_skip} files")
    if error_count > 0:
        print(f"❌ Thất bại: {error_count} files")
    print(f"📌 Tiến độ: {progress_path}")
    print("="*50)

    return {
        "success_count": success_count,
        "error_count": error_count,
        "skipped_count": skipped_count,
        "skipped_resume_count": skipped_resume_count,
        "progress_file": str(progress_path),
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
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=MAX_NEW_TOKENS,
        help="Số token tối đa sinh ra mỗi dòng khi dịch",
    )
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
    parser.add_argument(
        "--no-translate-progress-resume",
        action="store_true",
        help="Tắt bỏ qua theo translate_progress.json (dịch lại mọi CSV). Mặc định: resume auto bật.",
    )
    parser.add_argument(
        "--translate-progress-filename",
        type=str,
        default="",
        help=(
            "Tên file JSON tiến độ trong thư mục logs/ (và bản legacy cùng tên ở thư mục gốc). "
            "Mặc định: translate_progress.json"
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
        max_new_tokens=args.max_new_tokens,
        cache_dir=(args.cache_dir or None),
        overwrite_translation=args.overwrite_translation,
        resume_translate=False if args.no_translate_progress_resume else None,
        progress_filename=(args.translate_progress_filename or None),
    )


if __name__ == "__main__":
    main()
