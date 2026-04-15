#!/usr/bin/env python3
"""
Hướng dẫn chạy (Phase 4 + Phase 5)
==================================

Chạy từ thư mục ``Bahnar_data`` (cùng cấp với file này), với môi trường Python đã cài
đủ dependency cho ``T2TT_bdq-vie`` (train/inference) và các script liên quan.

Pipeline thực hiện lần lượt:
    1. Fine-tune mô hình T2TT (``T2TT_bdq-vie/train.py``).
    2. Dịch lại toàn bộ CSV trong thư mục Master (``T2TT_bdq-vie/translate_transcript.py``).
    3. QA bản dịch (``translation_qa.py``) — lỗi QA không dừng pipeline.
    4. Sinh prompt alignment vòng 2 (``generate_prompts_final_align.py``, ``--type-prompt Master``).

Đường dẫn mặc định (theo ``--date-tag``, mặc định ``yt_vtv5_playlist_200``):
    - Master CSV: ``VAD_ASR_results/Master/vad_asr_output_<date-tag>/``
    - OCR:        ``OCR_results/OCR_Vie_txt_<date-tag>/``
    - Prompt:     ``Prompts_Master/prompts_output_<date-tag>/``
    - JSON align: ``Align_result_json/Master_results/align_<date-tag>/``
    - Config:     ``T2TT_bdq-vie/config.json``

Ví dụ
-----

Chạy đủ bước (train + inference + prompts), dùng mặc định::

    cd /path/to/Bahnar_data
    python phase4_phase5_pipeline.py

Chỉ đổi mã ngày (tự dựng các đường dẫn trên)::

    python phase4_phase5_pipeline.py --date-tag 22_03_2026

Bỏ qua fine-tune, dùng checkpoint mới nhất trong ``training.output_dir`` của config::

    python phase4_phase5_pipeline.py --skip-train

Chỉ định checkpoint và thư mục Master rõ ràng::

    python phase4_phase5_pipeline.py \\
        --skip-train \\
        --checkpoint-dir /path/to/checkpoint-12345 \\
        --master-dir /path/to/VAD_ASR_results/Master/vad_asr_output_22_03_2026 \\
        --date-tag 22_03_2026

Config train khác mặc định::

    python phase4_phase5_pipeline.py --config /path/to/config.json

Xem đầy đủ tham số::

    python phase4_phase5_pipeline.py -h
"""

import argparse
import json
import subprocess
import sys
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
T2TT_DIR = BASE_DIR / "T2TT_bdq-vie"
DEFAULT_CONFIG = str(T2TT_DIR / "config.json")
DEFAULT_DATE_TAG = "08_04_2026"
DEFAULT_MASTER_DIR = str(BASE_DIR / f"VAD_ASR_results/Master/{DEFAULT_DATE_TAG}")
DEFAULT_OCR_DIR = str(BASE_DIR / f"OCR_results/OCR_Vie_txt_{DEFAULT_DATE_TAG}")
DEFAULT_PROMPT_OUTPUT_DIR = str(BASE_DIR / f"Prompts_Master/{DEFAULT_DATE_TAG}")
DEFAULT_SRC_COLUMN = "transcript"
DEFAULT_BATCH_SIZE = 16
DEFAULT_MAX_NEW_TOKENS = 512
DEFAULT_MODEL_CACHE_DIR = str(BASE_DIR / "T2TT_bdq-vie/model_cache")
# None → tự chọn checkpoint mới nhất trong training.output_dir của config.
DEFAULT_CHECKPOINT_DIR: str | None = None
CHECKPOINT_DIR_GLOB = "checkpoint-*"


def run_command(command: list[str], cwd: str, check: bool = True) -> None:
    print(f"\n▶ Run command: {' '.join(command)}")
    subprocess.run(command, cwd=cwd, check=check)


def load_output_dir_from_config(config_path: str) -> Path:
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    output_dir_raw = cfg.get("training", {}).get("output_dir")
    if not output_dir_raw:
        raise ValueError(f"Không tìm thấy training.output_dir trong config: {config_path}")

    output_dir = Path(output_dir_raw)
    if not output_dir.is_absolute():
        output_dir = (Path(config_path).parent / output_dir).resolve()
    return output_dir


def find_latest_checkpoint(output_dir: Path) -> Path:
    if not output_dir.exists():
        raise FileNotFoundError(f"Output dir không tồn tại: {output_dir}")

    # Chọn theo thời gian sửa folder (mtime) để phản ánh checkpoint "mới nhất" thực sự.
    # (Trong thực tế có thể có step lớn hơn nhưng được copy/restore sau đó.)
    candidates: list[tuple[float, Path]] = []
    for p in output_dir.glob(CHECKPOINT_DIR_GLOB):
        if not p.is_dir():
            continue
        try:
            mtime = p.stat().st_mtime
        except OSError:
            continue
        candidates.append((mtime, p))

    if not candidates:
        raise FileNotFoundError(f"Không tìm thấy {CHECKPOINT_DIR_GLOB} trong {output_dir}")

    # Sort theo mtime tăng dần, lấy cái mới nhất.
    candidates.sort(key=lambda x: x[0])
    return candidates[-1][1]


def main():
    parser = argparse.ArgumentParser(
        description="Phase 4 + 5 pipeline: fine-tune -> inference Master -> generate prompts Master",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="Path config.json cho train.py")
    parser.add_argument("--date-tag", default=DEFAULT_DATE_TAG, help="Mã ngày để dựng default path")
    parser.add_argument("--master-dir", default="", help="Thư mục Master CSV cần dịch lại")
    parser.add_argument("--ocr-dir", default="", help="Thư mục OCR CSV để tạo prompt")
    parser.add_argument("--prompt-output-dir", default="", help="Thư mục output prompt")
    parser.add_argument("--result-dir", default="", help="Thư mục JSON align rỗng")
    parser.add_argument("--src-column", default=DEFAULT_SRC_COLUMN, help="Cột nguồn Bahnar trong Master CSV")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE, help="Batch size inference")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=DEFAULT_MAX_NEW_TOKENS,
        help="Max new tokens per line when translating Master CSV",
    )
    parser.add_argument(
        "--model-cache-dir",
        default=DEFAULT_MODEL_CACHE_DIR,
        help="HuggingFace cache dir cho inference",
    )
    parser.add_argument("--skip-train", action="store_true", help="Bỏ qua fine-tune, dùng checkpoint mới nhất hiện có")
    parser.add_argument(
        "--checkpoint-dir",
        default=DEFAULT_CHECKPOINT_DIR,
        help="Bỏ qua auto-find và dùng checkpoint này; mặc định theo DEFAULT_CHECKPOINT_DIR trong script (None = auto)",
    )
    args = parser.parse_args()

    date_tag = args.date_tag
    master_dir = args.master_dir or str(BASE_DIR / f"VAD_ASR_results/Master/{date_tag}")
    ocr_dir = args.ocr_dir or str(BASE_DIR / f"OCR_results/OCR_Vie_txt_{date_tag}")
    prompt_output_dir = args.prompt_output_dir or str(BASE_DIR / f"Prompts_Master/{date_tag}")
    result_dir = args.result_dir or str(BASE_DIR / f"Align_result_json/Master_results/align_{date_tag}")

    print("\n" + "=" * 70)
    print("▶ PHASE 4 + 5 PIPELINE")
    print("=" * 70)

    # 1) Fine-tuning
    if args.skip_train:
        print("⏭️  Skip fine-tuning (--skip-train)")
    else:
        print("\n" + "=" * 70)
        print("▶ PHASE 4: Fine-tuning T2TT")
        print("=" * 70)
        run_command(
            [sys.executable, "train.py", "--config", args.config],
            cwd=str(T2TT_DIR),
        )

    # 2) Resolve checkpoint cho inference
    if args.checkpoint_dir is not None and str(args.checkpoint_dir).strip():
        checkpoint_dir = Path(args.checkpoint_dir).resolve()
    else:
        output_dir = load_output_dir_from_config(args.config)
        checkpoint_dir = find_latest_checkpoint(output_dir)
    print(f"✅ Using checkpoint for inference: {checkpoint_dir}")

    # 3) Inference toàn bộ Master CSV
    print("\n" + "=" * 70)
    print("▶ PHASE 5.1: Inference lại Master CSV")
    print("=" * 70)
    run_command(
        [
            sys.executable,
            "translate_transcript.py",
            "--input-folder",
            master_dir,
            "--model-dir",
            str(checkpoint_dir),
            "--translate-progress-filename",
            "master_progress.json",
            "--src-column",
            args.src_column,
            "--batch-size",
            str(args.batch_size),
            "--max-new-tokens",
            str(args.max_new_tokens),
            "--cache-dir",
            args.model_cache_dir,
        ],
        cwd=str(T2TT_DIR),
    )

    # 4) QA translation outputs (log only, do not stop pipeline)
    print("\n" + "=" * 70)
    print("▶ PHASE 5.1b: QA Translation (CSV)")
    print("=" * 70)
    qa_log_dir = Path(master_dir) / "logs"
    qa_log_dir.mkdir(parents=True, exist_ok=True)
    try:
        run_command(
            [
                sys.executable,
                str(BASE_DIR / "translation_qa.py"),
                "--mode",
                "csv",
                "--csv-dir",
                master_dir,
                "--src-col",
                args.src_column,
                "--tgt-col",
                "Translation",
                "--output-dir",
                str(qa_log_dir),
            ],
            cwd=str(BASE_DIR),
            check=False,
        )
    except Exception as e:
        print(f"⚠️  QA step failed but pipeline will continue: {e}")

    # 5) Generate prompts Master
    print("\n" + "=" * 70)
    print("▶ PHASE 5.2: Generate prompts (Master)")
    print("=" * 70)
    run_command(
        [
            sys.executable,
            str(BASE_DIR / "generate_prompts_final_align.py"),
            "--type-prompt",
            "Master",
            "--date-tag",
            date_tag,
            "--asr-dir",
            master_dir,
            "--ocr-dir",
            ocr_dir,
            "--output-dir",
            prompt_output_dir,
            "--result-dir",
            result_dir,
        ],
        cwd=str(BASE_DIR),
    )

    print("\n" + "=" * 70)
    print("🏁 DONE PHASE 4 + 5")
    print("=" * 70)
    print(f"Config           : {args.config}")
    print(f"Checkpoint       : {checkpoint_dir}")
    print(f"Master CSV dir   : {master_dir}")
    print(f"OCR dir          : {ocr_dir}")
    print(f"Prompt output dir: {prompt_output_dir}")
    print(f"Result JSON dir  : {result_dir}")


if __name__ == "__main__":
    main()
