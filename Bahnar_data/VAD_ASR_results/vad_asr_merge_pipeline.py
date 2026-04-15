#!/usr/bin/env python3
"""
Pipeline gộp Phase 2a + translate + Phase 3:
    1. VAD + ASR  (vad_asr_pipeline.run_pipeline)
    2. Dịch Bahnar → Việt, thêm cột Translation  (translate_transcript.run_translate)
    3. Gộp segment theo silence / token limit  (merge_vad_segments.run_merge)

Usage:
    python vad_asr_merge_pipeline.py \\
        --input_dir   /path/to/m4a_files \\
        --vad_asr_dir /path/to/intermediate_csv \\
        --output_dir  /path/to/merged_csv \\
        --model_dir   /path/to/t2tt_checkpoint

    # Bỏ qua Phase 2a nếu CSV đã có sẵn (resume từ bước translate):
    python vad_asr_merge_pipeline.py \\
        --skip_vad_asr \\
        --vad_asr_dir /path/to/existing_csv \\
        --output_dir  /path/to/merged_csv \\
        --model_dir   /path/to/t2tt_checkpoint

    # Bỏ qua cả Phase 2a + translate (chỉ chạy merge):
    python vad_asr_merge_pipeline.py \\
        --skip_vad_asr --skip_translate \\
        --vad_asr_dir /path/to/csv_with_translation \\
        --output_dir  /path/to/merged_csv

    # Translate nhưng không ghi đè CSV đã có cột Translation:
    python vad_asr_merge_pipeline.py \\
        --skip_vad_asr --no-translate-overwrite \\
        --vad_asr_dir /path/to/csv \\
        --output_dir  /path/to/merged_csv \\
        --model_dir   /path/to/t2tt_checkpoint
"""

import argparse
import sys
import json
from pathlib import Path
from datetime import datetime

# Thêm T2TT vào path để import translate_transcript
T2TT_DIR = str(Path(__file__).parent.parent / "T2TT_bdq-vie")
if T2TT_DIR not in sys.path:
    sys.path.insert(0, T2TT_DIR)


# ==================== CONFIG MẶC ĐỊNH ====================
# Chỉ cần đổi mã ngày, các path auto follow theo.
DATE_TAG = "yt_vtv5_playlist_400"

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = str(BASE_DIR / f"Raw_videos_data/bahnar_processed_{DATE_TAG}")
DEFAULT_VAD_ASR_DIR = str(BASE_DIR / f"VAD_ASR_results/Master/{DATE_TAG}")
DEFAULT_MODEL_DIR = str(BASE_DIR / "T2TT_bdq-vie/bahnar_viet_t2t_kd/checkpoint-2535")
DEFAULT_MODEL_CACHE_DIR = str(BASE_DIR / "T2TT_bdq-vie/model_cache")
# Silero VAD + fairseq2 ASR (FAIRSEQ2_CACHE_DIR) — tách khỏi cache T2TT/HF merge
DEFAULT_ASR_CACHE_DIR = str(BASE_DIR / "VAD_ASR_results/model_cache")

# VAD + ASR
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_DURATION = 38.0
DEFAULT_MIN_DURATION = 2.0
DEFAULT_MAX_SILENCE = 2.0
DEFAULT_SEGMENT_PAD_S = 0.032
DEFAULT_DEVICE = None  # None = auto-detect

# Translate
DEFAULT_SRC_COLUMN = "transcript"
DEFAULT_TRANSLATE_BATCH_SIZE = 32
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_NUM_BEAMS = 1  # beam search (1 = greedy); khớp translate_transcript.NUM_BEAMS
# True: luôn chạy T2TT và ghi đè cột Translation. False: chỉ bỏ qua CSV đã có Translation đủ từng dòng (không rỗng).
DEFAULT_TRANSLATE_OVERWRITE = True
# Tên file JSON tiến độ trong logs/ (và legacy ở thư mục gốc) — bước 1: CSV VAD+ASR; bước 2: CSV sau merge.
DEFAULT_TRANSLATE_PROGRESS_FILENAME = "translate_progress.json"
DEFAULT_TRANSLATE_PROGRESS_FILENAME_MERGED = "translate_progress_merged.json"

# Merge
DEFAULT_SILENCE_THRESHOLD = 5.0 # seconds
DEFAULT_MAX_TOKENS = 512 # tokens
DEFAULT_TOKENIZER = "unsloth/Qwen3.5-4B"

DEFAULT_OUTPUT_DIR = str(BASE_DIR / f"VAD_ASR_results/Translate/vad_asr_output_merged_silence{DEFAULT_SILENCE_THRESHOLD}s_tokens{DEFAULT_MAX_TOKENS}_{DATE_TAG}")


class TeeStream:
    """Ghi đồng thời ra terminal và file log."""

    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for stream in self.streams:
            stream.write(data)
        return len(data)

    def flush(self):
        for stream in self.streams:
            stream.flush()


def _iso_now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def _load_progress(progress_path: Path) -> dict:
    if not progress_path.exists():
        return {"created_at": _iso_now(), "phases": {}}
    try:
        with open(progress_path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        # Nếu file progress lỗi format thì reset để pipeline vẫn chạy được.
        return {"created_at": _iso_now(), "phases": {}}


def _save_progress(progress_path: Path, progress_data: dict) -> None:
    progress_path.parent.mkdir(parents=True, exist_ok=True)
    with open(progress_path, "w", encoding="utf-8") as f:
        json.dump(progress_data, f, ensure_ascii=False, indent=2)


def _mark_phase(progress_data: dict, progress_path: Path, phase_name: str, status: str, **extra) -> None:
    phase_data = {
        "status": status,
        "updated_at": _iso_now(),
    }
    phase_data.update(extra)
    progress_data.setdefault("phases", {})[phase_name] = phase_data
    progress_data["last_updated_at"] = _iso_now()
    _save_progress(progress_path, progress_data)


def main():
    parser = argparse.ArgumentParser(
        description="VAD + ASR → Translate → Merge segments pipeline",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )

    # I/O
    parser.add_argument(
        "--input_dir",
        default=DEFAULT_INPUT_DIR,
        help=f"Thư mục chứa file audio (m4a, wav, flac, mp3, ogg, ...) (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument("--vad_asr_dir", default=DEFAULT_VAD_ASR_DIR,
                        help=f"Thư mục CSV trung gian từ VAD+ASR (default: {DEFAULT_VAD_ASR_DIR})")
    parser.add_argument("--output_dir", default=DEFAULT_OUTPUT_DIR,
                        help=f"Thư mục CSV đầu ra sau khi gộp (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument(
        "--log_file",
        default="",
        help=(
            "File log pipeline. Nếu để trống sẽ tự tạo trong --output_dir "
            "với tên pipeline_YYYYmmdd_HHMMSS.log"
        ),
    )
    parser.add_argument(
        "--progress_file",
        default="",
        help=(
            "File JSON lưu tiến độ pipeline. Nếu để trống sẽ tự tạo trong "
            "--output_dir với tên pipeline_progress.json"
        ),
    )
    parser.add_argument(
        "--resume",
        action="store_true",
        help="Resume theo progress file: phase nào đã completed sẽ tự bỏ qua",
    )

    # Skip flags
    parser.add_argument("--skip_vad_asr", action="store_true",
                        help="Bỏ qua Phase 2a (VAD+ASR), dùng CSV đã có trong --vad_asr_dir")
    parser.add_argument("--skip_translate", action="store_true",
                        help="Bỏ qua bước dịch (giả sử CSV đã có cột Translation)")

    # VAD + ASR args
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE,
                        help=f"ASR batch size (default: {DEFAULT_BATCH_SIZE})")
    parser.add_argument("--max_duration", type=float, default=DEFAULT_MAX_DURATION,
                        help=f"Max segment duration giây (default: {DEFAULT_MAX_DURATION})")
    parser.add_argument("--min_duration", type=float, default=DEFAULT_MIN_DURATION,
                        help=f"Min segment duration giây (default: {DEFAULT_MIN_DURATION})")
    parser.add_argument("--max_silence", type=float, default=DEFAULT_MAX_SILENCE,
                        help=f"Max silence giữa speech segments — chia tiếp nếu vượt ngưỡng, giây (default: {DEFAULT_MAX_SILENCE})")
    parser.add_argument("--segment_pad_s", type=float, default=DEFAULT_SEGMENT_PAD_S,
                        help=f"Pad mỗi bên khi cắt segment, giây (default: {DEFAULT_SEGMENT_PAD_S})")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE,
                        help="Device (cuda:0, cuda:1, cpu). Default: auto-detect")
    parser.add_argument(
        "--asr_cache_dir",
        default=DEFAULT_ASR_CACHE_DIR,
        help=f"Cache VAD+ASR (Silero hub + fairseq2). Default: {DEFAULT_ASR_CACHE_DIR}",
    )

    # Translate args
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR,
                        help=f"Thư mục checkpoint T2TT model (default: {DEFAULT_MODEL_DIR})")
    parser.add_argument("--model_cache_dir", default=DEFAULT_MODEL_CACHE_DIR,
                        help=f"Thư mục cache HuggingFace (default: {DEFAULT_MODEL_CACHE_DIR})")
    parser.add_argument("--src_column", default=DEFAULT_SRC_COLUMN,
                        help=f"Tên cột transcript nguồn (default: {DEFAULT_SRC_COLUMN})")
    parser.add_argument("--translate_batch_size", type=int, default=DEFAULT_TRANSLATE_BATCH_SIZE,
                        help=f"Batch size khi dịch (default: {DEFAULT_TRANSLATE_BATCH_SIZE})")
    parser.add_argument(
        "--max_new_tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help=f"Số token tối đa sinh khi dịch mỗi segment (default: {DEFAULT_MAX_NEW_TOKENS})",
    )
    parser.add_argument("--num_beams", type=int, default=DEFAULT_NUM_BEAMS,
                        help=f"Số beams beam search khi dịch (default: {DEFAULT_NUM_BEAMS}; 1 = greedy)")
    parser.add_argument(
        "--translate-overwrite",
        action=argparse.BooleanOptionalAction,
        default=DEFAULT_TRANSLATE_OVERWRITE,
        help=(
            "Ghi đè bản dịch mỗi lần chạy translate (mặc định: bật). "
            "Dùng --no-translate-overwrite để chỉ giữ nguyên file đã có Translation đầy đủ "
            "(mọi dòng không rỗng); có ô trống thì vẫn dịch lại."
        ),
    )
    parser.add_argument(
        "--no-translate-progress-resume",
        action="store_true",
        help=(
            "Tắt bỏ qua CSV theo vad_asr_dir/translate_progress.json. "
            "Mặc định không truyền: resume auto bật (skip file đã completed trong JSON)."
        ),
    )
    parser.add_argument(
        "--translate_progress_filename",
        default=DEFAULT_TRANSLATE_PROGRESS_FILENAME,
        help=(
            "Tên file JSON tiến độ (trong logs/) cho bước dịch trên --vad_asr_dir "
            f"(mặc định: {DEFAULT_TRANSLATE_PROGRESS_FILENAME})."
        ),
    )
    parser.add_argument(
        "--translate_progress_filename_merged",
        default=DEFAULT_TRANSLATE_PROGRESS_FILENAME_MERGED,
        help=(
            "Tên file JSON tiến độ cho bước dịch trên --output_dir sau khi merge "
            f"(mặc định: {DEFAULT_TRANSLATE_PROGRESS_FILENAME_MERGED}). "
            "Chỉ dùng khi không bật --no-translate-merged."
        ),
    )
    parser.add_argument(
        "--translate-merged",
        action=argparse.BooleanOptionalAction,
        default=False,
        help=(
            "Sau merge, dịch lại toàn bộ CSV trong --output_dir (cùng model/cột transcript). "
            "Dùng cùng --translate_progress_filename_merged cho file tiến độ riêng. "
            "run_full_pipeline.sh bật sẵn bước này khi cần hai bước dịch."
        ),
    )

    # Merge args
    parser.add_argument("--silence_threshold", type=float, default=DEFAULT_SILENCE_THRESHOLD,
                        help=f"Ngưỡng silence để gộp segment, giây (default: {DEFAULT_SILENCE_THRESHOLD})")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help=f"Số token tối đa mỗi segment sau gộp (default: {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                        help=f"HuggingFace tokenizer (default: {DEFAULT_TOKENIZER})")

    args = parser.parse_args()
    output_dir_path = Path(args.output_dir)
    output_dir_path.mkdir(parents=True, exist_ok=True)

    log_path = Path(args.log_file) if args.log_file else (
        output_dir_path / f"pipeline_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    progress_path = Path(args.progress_file) if args.progress_file else (output_dir_path / "pipeline_progress.json")
    progress_data = _load_progress(progress_path)
    _save_progress(progress_path, progress_data)

    with open(log_path, "a", encoding="utf-8") as log_f:
        original_stdout = sys.stdout
        original_stderr = sys.stderr
        sys.stdout = TeeStream(original_stdout, log_f)
        sys.stderr = TeeStream(original_stderr, log_f)
        try:
            print("=" * 70)
            print("📝 PIPELINE LOGGING ENABLED")
            print("=" * 70)
            print(f"   Log file       : {log_path}")
            print(f"   Started at     : {datetime.now().isoformat(timespec='seconds')}")
            print(f"   Progress file  : {progress_path}")
            print(f"   Resume mode    : {'ON' if args.resume else 'OFF'}")
            print(
                f"   Translate overwrite : {'ON (ghi đè Translation)' if args.translate_overwrite else 'OFF (bỏ qua nếu Translation đủ từng dòng)'}"
            )
            tpf = args.translate_progress_filename
            tpm = args.translate_progress_filename_merged
            print(
                f"   Translate progress resume : {'OFF' if args.no_translate_progress_resume else f'ON (auto, logs/{tpf} trên vad_asr_dir)'}"
            )
            print(
                f"   Translate merged pass      : {'ON' if args.translate_merged else 'OFF'} "
                f"(tiến độ: logs/{tpm} trên output_dir khi bật)"
            )
            print("=" * 70)

            # ── Phase 2a: VAD + ASR ──────────────────────────────────────────────────
            vad_asr_completed = (
                progress_data.get("phases", {}).get("vad_asr", {}).get("status") == "completed"
            )
            should_skip_vad_asr = args.skip_vad_asr or (args.resume and vad_asr_completed)
            if should_skip_vad_asr:
                print("⏭️  [Phase 2a] Bỏ qua VAD+ASR (--skip_vad_asr)")
                if args.resume and vad_asr_completed and not args.skip_vad_asr:
                    print("   ↳ Resume: phase 'vad_asr' đã completed trước đó")
            else:
                print("\n" + "=" * 70)
                print("▶  PHASE 2a: VAD + ASR")
                print("=" * 70)
                from vad_asr_pipeline import run_pipeline
                _mark_phase(progress_data, progress_path, "vad_asr", "running")
                try:
                    run_pipeline(
                        input_dir=args.input_dir,
                        output_dir=args.vad_asr_dir,
                        batch_size=args.batch_size,
                        max_duration=args.max_duration,
                        min_duration=args.min_duration,
                        max_silence=args.max_silence,
                        segment_pad_s=args.segment_pad_s,
                        device=args.device,
                        cache_dir=args.asr_cache_dir,
                    )
                except Exception as e:
                    _mark_phase(progress_data, progress_path, "vad_asr", "failed", error=str(e))
                    raise
                _mark_phase(progress_data, progress_path, "vad_asr", "completed")

            # ── Translate: Bahnar → Việt ─────────────────────────────────────────────
            translate_completed = (
                progress_data.get("phases", {}).get("translate", {}).get("status") == "completed"
            )
            should_skip_translate = args.skip_translate or (args.resume and translate_completed)
            if should_skip_translate:
                print("⏭️  [Translate] Bỏ qua dịch (--skip_translate)")
                if args.resume and translate_completed and not args.skip_translate:
                    print("   ↳ Resume: phase 'translate' đã completed trước đó")
            else:
                print("\n" + "=" * 70)
                print("▶  TRANSLATE: Bahnar → Việt")
                print("=" * 70)
                from translate_transcript import run_translate
                _mark_phase(progress_data, progress_path, "translate", "running")
                try:
                    run_translate(
                        input_folder=args.vad_asr_dir,
                        model_dir=args.model_dir,
                        src_column=args.src_column,
                        batch_size=args.translate_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        cache_dir=args.model_cache_dir,
                        overwrite_translation=args.translate_overwrite,
                        num_beams=args.num_beams,
                        resume_translate=(
                            False if args.no_translate_progress_resume else None
                        ),
                        progress_filename=args.translate_progress_filename,
                    )
                except Exception as e:
                    _mark_phase(progress_data, progress_path, "translate", "failed", error=str(e))
                    raise
                _mark_phase(progress_data, progress_path, "translate", "completed")

            # ── Phase 3: Merge segments ──────────────────────────────────────────────
            merge_completed = (
                progress_data.get("phases", {}).get("merge", {}).get("status") == "completed"
            )
            if args.resume and merge_completed:
                print("⏭️  [Phase 3] Bỏ qua merge (resume: đã completed)")
                stats = progress_data.get("phases", {}).get("merge", {}).get("stats", {})
            else:
                print("\n" + "=" * 70)
                print("▶  PHASE 3: Merge segments")
                print("=" * 70)
                from merge_vad_segments import run_merge
                _mark_phase(progress_data, progress_path, "merge", "running")
                try:
                    stats = run_merge(
                        input_folder=args.vad_asr_dir,
                        output_folder=args.output_dir,
                        silence_threshold=args.silence_threshold,
                        max_tokens=args.max_tokens,
                        tokenizer_name=args.tokenizer,
                        cache_dir=args.model_cache_dir,
                    )
                except Exception as e:
                    _mark_phase(progress_data, progress_path, "merge", "failed", error=str(e))
                    raise
                _mark_phase(progress_data, progress_path, "merge", "completed", stats=stats)

            # ── Translate (merged CSV): Bahnar → Việt lần 2 ───────────────────────────
            translate_merged_completed = (
                progress_data.get("phases", {}).get("translate_merged", {}).get("status")
                == "completed"
            )
            should_skip_translate_merged = (
                args.skip_translate
                or not args.translate_merged
                or (args.resume and translate_merged_completed)
            )
            if should_skip_translate_merged:
                if args.translate_merged and args.skip_translate:
                    print("⏭️  [Translate merged] Bỏ qua (--skip_translate)")
                elif args.translate_merged and args.resume and translate_merged_completed:
                    print("⏭️  [Translate merged] Bỏ qua (resume: phase đã completed)")
            else:
                print("\n" + "=" * 70)
                print("▶  TRANSLATE (merged): Bahnar → Việt trên CSV sau merge")
                print("=" * 70)
                from translate_transcript import run_translate

                _mark_phase(progress_data, progress_path, "translate_merged", "running")
                try:
                    run_translate(
                        input_folder=args.output_dir,
                        model_dir=args.model_dir,
                        src_column=args.src_column,
                        batch_size=args.translate_batch_size,
                        max_new_tokens=args.max_new_tokens,
                        cache_dir=args.model_cache_dir,
                        overwrite_translation=args.translate_overwrite,
                        num_beams=args.num_beams,
                        resume_translate=(
                            False if args.no_translate_progress_resume else None
                        ),
                        progress_filename=args.translate_progress_filename_merged,
                    )
                except Exception as e:
                    _mark_phase(
                        progress_data,
                        progress_path,
                        "translate_merged",
                        "failed",
                        error=str(e),
                    )
                    raise
                _mark_phase(progress_data, progress_path, "translate_merged", "completed")

            # ── Summary ──────────────────────────────────────────────────────────────
            print("\n" + "=" * 70)
            print("🏁 PIPELINE HOÀN TẤT")
            print("=" * 70)
            print(f"   Input audio    : {args.input_dir}")
            print(f"   VAD+ASR CSV    : {args.vad_asr_dir}")
            print(f"   Merged CSV     : {args.output_dir}")
            if stats:
                print(f"   Files merged   : {stats.get('total_files', 0)}")
                if stats.get("total_orig_segments"):
                    print(f"   Segments       : {stats.get('total_orig_segments')} → {stats.get('total_merged_segments')}")
        finally:
            print(f"\n🧾 Log đã lưu tại: {log_path}")
            sys.stdout = original_stdout
            sys.stderr = original_stderr


if __name__ == "__main__":
    main()
