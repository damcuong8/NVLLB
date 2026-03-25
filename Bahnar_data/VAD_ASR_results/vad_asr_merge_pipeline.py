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
"""

import argparse
import sys
from pathlib import Path

# Thêm T2TT vào path để import translate_transcript
T2TT_DIR = str(Path(__file__).parent.parent / "T2TT_bdq-vie")
if T2TT_DIR not in sys.path:
    sys.path.insert(0, T2TT_DIR)


# ==================== CONFIG MẶC ĐỊNH ====================
# Chỉ cần đổi mã ngày, các path auto follow theo.
DATE_TAG = "22_03_2026"

BASE_DIR = Path(__file__).resolve().parents[1]
DEFAULT_INPUT_DIR = str(BASE_DIR / f"Raw_videos_data/bahnar_processed_{DATE_TAG}")
DEFAULT_VAD_ASR_DIR = str(BASE_DIR / f"VAD_ASR_results/Master/vad_asr_output_{DATE_TAG}")
DEFAULT_MODEL_DIR = str(BASE_DIR / "T2TT_bdq-vie/bahnar_viet_t2t/checkpoint-4074")
DEFAULT_MODEL_CACHE_DIR = str(BASE_DIR / "T2TT_bdq-vie/model_cache")

# VAD + ASR
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_DURATION = 38.0
DEFAULT_MIN_DURATION = 2.0
DEFAULT_SEGMENT_PAD_S = 0.032
DEFAULT_DEVICE = None  # None = auto-detect

# Translate
DEFAULT_SRC_COLUMN = "transcript"
DEFAULT_TRANSLATE_BATCH_SIZE = 16
DEFAULT_MAX_SEQ_LENGTH = 32768

# Merge
DEFAULT_SILENCE_THRESHOLD = 5.0 # seconds
DEFAULT_MAX_TOKENS = 512 # tokens
DEFAULT_TOKENIZER = "unsloth/Qwen3-4B"

DEFAULT_OUTPUT_DIR = str(BASE_DIR / f"VAD_ASR_results/Translate/vad_asr_output_merged_silence{DEFAULT_SILENCE_THRESHOLD}s_tokens{DEFAULT_MAX_TOKENS}_{DATE_TAG}")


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
    parser.add_argument("--segment_pad_s", type=float, default=DEFAULT_SEGMENT_PAD_S,
                        help=f"Pad mỗi bên khi cắt segment, giây (default: {DEFAULT_SEGMENT_PAD_S})")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE,
                        help="Device (cuda:0, cuda:1, cpu). Default: auto-detect")

    # Translate args
    parser.add_argument("--model_dir", default=DEFAULT_MODEL_DIR,
                        help=f"Thư mục checkpoint T2TT model (default: {DEFAULT_MODEL_DIR})")
    parser.add_argument("--model_cache_dir", default=DEFAULT_MODEL_CACHE_DIR,
                        help=f"Thư mục cache HuggingFace (default: {DEFAULT_MODEL_CACHE_DIR})")
    parser.add_argument("--src_column", default=DEFAULT_SRC_COLUMN,
                        help=f"Tên cột transcript nguồn (default: {DEFAULT_SRC_COLUMN})")
    parser.add_argument("--translate_batch_size", type=int, default=DEFAULT_TRANSLATE_BATCH_SIZE,
                        help=f"Batch size khi dịch (default: {DEFAULT_TRANSLATE_BATCH_SIZE})")
    parser.add_argument("--max_seq_length", type=int, default=DEFAULT_MAX_SEQ_LENGTH,
                        help=f"Max sequence length cho T2TT (default: {DEFAULT_MAX_SEQ_LENGTH})")

    # Merge args
    parser.add_argument("--silence_threshold", type=float, default=DEFAULT_SILENCE_THRESHOLD,
                        help=f"Ngưỡng silence để gộp segment, giây (default: {DEFAULT_SILENCE_THRESHOLD})")
    parser.add_argument("--max_tokens", type=int, default=DEFAULT_MAX_TOKENS,
                        help=f"Số token tối đa mỗi segment sau gộp (default: {DEFAULT_MAX_TOKENS})")
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER,
                        help=f"HuggingFace tokenizer (default: {DEFAULT_TOKENIZER})")

    args = parser.parse_args()

    # ── Phase 2a: VAD + ASR ──────────────────────────────────────────────────
    if args.skip_vad_asr:
        print("⏭️  [Phase 2a] Bỏ qua VAD+ASR (--skip_vad_asr)")
    else:
        print("\n" + "=" * 70)
        print("▶  PHASE 2a: VAD + ASR")
        print("=" * 70)
        from vad_asr_pipeline import run_pipeline
        run_pipeline(
            input_dir=args.input_dir,
            output_dir=args.vad_asr_dir,
            batch_size=args.batch_size,
            max_duration=args.max_duration,
            min_duration=args.min_duration,
            segment_pad_s=args.segment_pad_s,
            device=args.device,
            cache_dir=args.model_cache_dir,
        )

    # ── Translate: Bahnar → Việt ─────────────────────────────────────────────
    if args.skip_translate:
        print("⏭️  [Translate] Bỏ qua dịch (--skip_translate)")
    else:
        print("\n" + "=" * 70)
        print("▶  TRANSLATE: Bahnar → Việt")
        print("=" * 70)
        from translate_transcript import run_translate
        run_translate(
            input_folder=args.vad_asr_dir,
            model_dir=args.model_dir,
            src_column=args.src_column,
            batch_size=args.translate_batch_size,
            max_seq_length=args.max_seq_length,
            cache_dir=args.model_cache_dir,
        )

    # ── Phase 3: Merge segments ──────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("▶  PHASE 3: Merge segments")
    print("=" * 70)
    from merge_vad_segments import run_merge
    stats = run_merge(
        input_folder=args.vad_asr_dir,
        output_folder=args.output_dir,
        silence_threshold=args.silence_threshold,
        max_tokens=args.max_tokens,
        tokenizer_name=args.tokenizer,
        cache_dir=args.model_cache_dir,
    )

    # ── Summary ──────────────────────────────────────────────────────────────
    print("\n" + "=" * 70)
    print("🏁 PIPELINE HOÀN TẤT")
    print("=" * 70)
    print(f"   Input audio    : {args.input_dir}")
    print(f"   VAD+ASR CSV    : {args.vad_asr_dir}")
    print(f"   Merged CSV     : {args.output_dir}")
    print(f"   Files merged   : {stats['total_files']}")
    if stats["total_orig_segments"]:
        print(f"   Segments       : {stats['total_orig_segments']} → {stats['total_merged_segments']}")


if __name__ == "__main__":
    main()
