#!/usr/bin/env python3
"""
Merge VAD ASR segments using bottom-up agglomerative strategy.
Always merge the adjacent pair with the smallest silence gap first,
stopping when all gaps > threshold or merging would exceed max tokens.

Typical usage (edit config variables below, then run):
    python merge_vad_segments.py

Optional (CLI overrides config):
    python merge_vad_segments.py --input-folders vad_asr_output_07_02_2026 vad_asr_output_03_03_2026 --output-folder out_dir
"""

import argparse
import heapq
from pathlib import Path

import pandas as pd
from pandas.errors import EmptyDataError
from transformers import AutoTokenizer


def read_csv_or_empty(csv_path: Path) -> pd.DataFrame:
    """Đọc CSV; file rỗng hoặc không có cột → DataFrame rỗng (không crash)."""
    try:
        return pd.read_csv(csv_path)
    except EmptyDataError:
        return pd.DataFrame()


# =========================
# CONFIG (EDIT HERE) — đường dẫn tuyệt đối
# =========================
BASE = "/home/uet/cuongdam/S2T/Bahnar_data/VAD_ASR_results"
DATE_TAG = "yt_vtv5_playlist_200"
IO_PAIRS = [
    # (input_folder, output_folder)
    (
        f"{BASE}/Master/vad_asr_output_{DATE_TAG}",
        f"{BASE}/Translate/vad_asr_output_merged_silence5.0s_tokens512_{DATE_TAG}",
    ),
]
SILENCE_THRESHOLD_S = 5.0
MAX_TOKENS = 512
TOKENIZER_NAME = "unsloth/Qwen3.5-4B"


def count_tokens(text: str, tokenizer) -> int:
    if not text or not isinstance(text, str):
        return 0
    return len(tokenizer.encode(text, add_special_tokens=False))


class SegmentGroup:
    """A group of one or more consecutive original segments."""

    __slots__ = ("orig_indices", "transcript", "translation", "row_data", "num_tokens")

    def __init__(self, row: pd.Series, idx: int, num_tokens: int):
        self.orig_indices = [idx]
        self.transcript = str(row.get("transcript", ""))
        trans = row.get("Translation", "")
        self.translation = "" if pd.isna(trans) else str(trans)
        self.row_data = row
        self.num_tokens = num_tokens

    @property
    def start_sample(self):
        return self.row_data["start_sample"]

    @property
    def end_sample(self):
        return self.row_data["end_sample"]

    @property
    def start_s(self):
        return self.row_data["start_s"]

    @property
    def end_s(self):
        return self.row_data["end_s"]

    @property
    def silence_after_s(self):
        return self.row_data["silence_after_s"]

    @property
    def file_duration_s(self):
        return self.row_data["file_duration_s"]

    @property
    def filename(self):
        return self.row_data["filename"]


def merge_groups(left: SegmentGroup, right: SegmentGroup, tokenizer) -> SegmentGroup:
    """Merge two adjacent groups into one, keeping left's start and right's end."""
    merged = SegmentGroup.__new__(SegmentGroup)
    merged.orig_indices = left.orig_indices + right.orig_indices
    merged.transcript = left.transcript + " " + right.transcript
    merged.translation = left.translation + " " + right.translation
    merged.num_tokens = count_tokens(merged.transcript, tokenizer)

    merged.row_data = left.row_data.copy()
    merged.row_data["end_sample"] = right.row_data["end_sample"]
    merged.row_data["end_s"] = right.row_data["end_s"]
    merged.row_data["duration_s"] = merged.row_data["end_s"] - merged.row_data["start_s"]
    merged.row_data["silence_after_s"] = right.row_data["silence_after_s"]
    return merged


def agglomerative_merge(groups: list[SegmentGroup], tokenizer, silence_threshold: float, max_tokens: int):
    """
    Bottom-up agglomerative merging using a doubly-linked list + min-heap.
    Always pick the adjacent pair with the smallest silence gap.
    """
    n = len(groups)
    if n <= 1:
        return groups

    # Doubly-linked list: prev[i], next[i] for navigation among active groups
    alive = [True] * n
    prev_node = [i - 1 for i in range(n)]
    next_node = [i + 1 for i in range(n)]

    # Track pairs that have been tried and failed (token overflow)
    blocked = set()

    # Min-heap: (silence_after_s, left_index, right_index, version)
    # version tracks validity — each group has a version counter
    version = [0] * n
    heap = []

    for i in range(n - 1):
        j = next_node[i]
        sil = groups[i].silence_after_s
        if sil <= silence_threshold:
            heapq.heappush(heap, (sil, i, j, version[i], version[j]))

    while heap:
        sil, li, ri, lv, rv = heapq.heappop(heap)

        if not alive[li] or not alive[ri]:
            continue
        if version[li] != lv or version[ri] != rv:
            continue
        if sil > silence_threshold:
            break
        if (li, ri) in blocked:
            continue

        merged_text = groups[li].transcript + " " + groups[ri].transcript
        merged_tokens = count_tokens(merged_text, tokenizer)
        if merged_tokens >= max_tokens:
            blocked.add((li, ri))
            continue

        # Perform merge: absorb ri into li
        groups[li] = merge_groups(groups[li], groups[ri], tokenizer)
        groups[li].num_tokens = merged_tokens
        alive[ri] = False
        version[li] += 1

        # Update linked list
        nxt = next_node[ri]
        next_node[li] = nxt
        if nxt < n:
            prev_node[nxt] = li

        # Push new edges into heap
        prv = prev_node[li]
        if prv >= 0 and alive[prv]:
            sil_left = groups[prv].silence_after_s
            if sil_left <= silence_threshold and (prv, li) not in blocked:
                heapq.heappush(heap, (sil_left, prv, li, version[prv], version[li]))

        if nxt < n and alive[nxt]:
            sil_right = groups[li].silence_after_s
            if sil_right <= silence_threshold and (li, nxt) not in blocked:
                heapq.heappush(heap, (sil_right, li, nxt, version[li], version[nxt]))

    return [g for i, g in enumerate(groups) if alive[i]]


def process_csv(csv_path: Path, tokenizer, silence_threshold: float, max_tokens: int) -> pd.DataFrame:
    df = read_csv_or_empty(csv_path)
    if df.empty:
        return pd.DataFrame()

    groups = []
    for idx, row in df.iterrows():
        tok_count = count_tokens(str(row.get("transcript", "")), tokenizer)
        groups.append(SegmentGroup(row, int(row["segment_index"]), tok_count))

    merged = agglomerative_merge(groups, tokenizer, silence_threshold, max_tokens)

    rows = []
    for seg_idx, g in enumerate(merged):
        row = {
            "filename": g.filename,
            "segment_index": seg_idx,
            "start_sample": g.start_sample,
            "end_sample": g.end_sample,
            "start_s": g.start_s,
            "end_s": g.end_s,
            "duration_s": g.end_s - g.start_s,
            "silence_after_s": g.silence_after_s,
            "file_duration_s": g.file_duration_s,
            "transcript": g.transcript,
        }
        row["Translation"] = g.translation
        row["num_tokens"] = g.num_tokens
        row["num_original_segments"] = len(g.orig_indices)
        rows.append(row)

    return pd.DataFrame(rows)


def run_merge(
    input_folder: str,
    output_folder: str,
    silence_threshold: float = SILENCE_THRESHOLD_S,
    max_tokens: int = MAX_TOKENS,
    tokenizer_name: str = TOKENIZER_NAME,
    cache_dir: str | None = None,
) -> dict:
    """
    Gộp các segment VAD/ASR trong một thư mục CSV.

    Args:
        input_folder: Thư mục chứa các file CSV đầu vào (output của vad_asr_pipeline + translate).
        output_folder: Thư mục lưu các file CSV đã gộp.
        silence_threshold: Ngưỡng silence để gộp (giây).
        max_tokens: Số token tối đa mỗi segment sau khi gộp.
        tokenizer_name: Tên tokenizer HuggingFace dùng để đếm token.
        cache_dir: Thư mục cache HuggingFace (None = dùng mặc định ~/.cache).

    Returns:
        dict với keys: total_files, total_orig_segments, total_merged_segments.
    """
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name, cache_dir=cache_dir)
    print(f"Tokenizer loaded. Silence threshold: {silence_threshold}s, Max tokens: {max_tokens}")

    input_path = Path(input_folder)
    output_path = Path(output_folder)
    output_path.mkdir(parents=True, exist_ok=True)

    if not input_path.is_dir():
        raise ValueError(f"Input folder không tồn tại: {input_folder}")

    csv_files = sorted(input_path.glob("*.csv"))
    print(f"\nProcessing folder: {input_folder} ({len(csv_files)} CSV files)")
    print(f"Output folder: {output_folder}")

    total_files = 0
    total_orig = 0
    total_merged = 0

    for csv_path in csv_files:
        orig_df = read_csv_or_empty(csv_path)
        orig_count = len(orig_df)

        merged_df = process_csv(csv_path, tokenizer, silence_threshold, max_tokens)
        merged_count = len(merged_df)

        out_path = output_path / csv_path.name
        merged_df.to_csv(out_path, index=False)

        total_files += 1
        total_orig += orig_count
        total_merged += merged_count

        print(f"  {csv_path.name}: {orig_count} -> {merged_count} segments")

    print(f"\n{'='*60}")
    print(f"Done. Processed {total_files} files.")
    if total_orig:
        print(f"Total segments: {total_orig} -> {total_merged} "
              f"(reduced by {total_orig - total_merged}, {(1 - total_merged/total_orig)*100:.1f}%)")

    return {
        "total_files": total_files,
        "total_orig_segments": total_orig,
        "total_merged_segments": total_merged,
    }


def main():
    parser = argparse.ArgumentParser(description="Merge VAD ASR segments (bottom-up agglomerative)")
    parser.add_argument("--input-folders", nargs="+", default=None,
                        help="Override input folders. If set, output goes to --output-folder.")
    parser.add_argument("--output-folder", default=None,
                        help="Override output folder (used only with --input-folders).")
    parser.add_argument("--silence-threshold", type=float, default=None,
                        help=f"Silence threshold in seconds (default: {SILENCE_THRESHOLD_S})")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help=f"Maximum tokens per merged segment (default: {MAX_TOKENS})")
    parser.add_argument("--tokenizer", default=None,
                        help=f"HuggingFace tokenizer name (default: {TOKENIZER_NAME})")
    args = parser.parse_args()

    silence_threshold = args.silence_threshold if args.silence_threshold is not None else SILENCE_THRESHOLD_S
    max_tokens = args.max_tokens if args.max_tokens is not None else MAX_TOKENS
    tokenizer_name = args.tokenizer if args.tokenizer is not None else TOKENIZER_NAME

    if args.input_folders is not None:
        if not args.output_folder:
            raise SystemExit("When using --input-folders, you must also provide --output-folder")
        run_pairs = [(folder, args.output_folder) for folder in args.input_folders]
    else:
        run_pairs = list(IO_PAIRS)

    for input_folder, output_folder in run_pairs:
        run_merge(
            input_folder=input_folder,
            output_folder=output_folder,
            silence_threshold=silence_threshold,
            max_tokens=max_tokens,
            tokenizer_name=tokenizer_name,
        )

    if args.input_folders is None:
        print("Outputs:")
        for in_name, out_name in run_pairs:
            print(f"  {in_name} -> {out_name}")


if __name__ == "__main__":
    main()
