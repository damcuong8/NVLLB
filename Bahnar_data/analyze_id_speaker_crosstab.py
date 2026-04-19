#!/usr/bin/env python3
"""
Phân tích giao [Loại ID: KT-XH, VH-TT, TT-CS, KH-CN] × [Người nói].

Người nói = phần thứ 3 của Audio_path khi tách bằng '/' (sau khi bỏ phần rỗng).
Ví dụ: ../Bahnar_audio_flac/CTV-Y_Minh_Son/KT-XH/... → CTV-Y_Minh_Son

Dòng không thuộc 4 tiền tố được gán loại KHÁC (thường là định dạng ID khác).
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path

CATEGORIES = ("KT-XH", "VH-TT", "TT-CS", "KH-CN")


def id_category(fid: str) -> str:
    for c in CATEGORIES:
        if fid.startswith(c):
            return c
    return "KHÁC"


def speaker_from_path(audio_path: str) -> str:
    parts = (audio_path or "").replace("\\", "/").split("/")
    parts = [p for p in parts if p]
    if len(parts) >= 3:
        return parts[2]
    return "(path_lỗi)"


def main() -> None:
    ap = argparse.ArgumentParser(description="Ma trận Loại ID × Người nói")
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "final_dataset" / "original_data.csv",
        help="File CSV (cột ID, Audio_path)",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Ghi bảng dài (category, speaker, n_rows, n_unique_ids) ra CSV",
    )
    args = ap.parse_args()

    cell_rows: Counter[tuple[str, str]] = Counter()
    cell_ids: defaultdict[tuple[str, str], set[str]] = defaultdict(set)

    with open(args.csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            fid = (row.get("ID") or "").strip()
            cat = id_category(fid)
            sp = speaker_from_path(row.get("Audio_path") or "")
            cell_rows[(cat, sp)] += 1
            cell_ids[(cat, sp)].add(fid)

    speakers = sorted({sp for _, sp in cell_rows.keys()}, key=str)
    cats_order = list(CATEGORIES)
    if any(cat == "KHÁC" for cat, _ in cell_rows):
        cats_order.append("KHÁC")

    def print_matrix(title: str, value_fn) -> None:
        print(f"\n=== {title} ===\n")
        w_cat = 10
        w_cell = max(8, min(20, max(len(s) for s in speakers) + 2))
        header = f"{'Loại ID':<{w_cat}}" + "".join(f"{s[: w_cell - 2]:>{w_cell}}" for s in speakers)
        print(header)
        print("-" * (w_cat + w_cell * len(speakers)))
        for cat in cats_order:
            line = f"{cat:<{w_cat}}"
            for sp in speakers:
                line += f"{value_fn(cat, sp):>{w_cell}}"
            print(line)
        print("-" * (w_cat + w_cell * len(speakers)))
        line = f"{'Tổng':<{w_cat}}"
        for sp in speakers:
            t = sum(value_fn(c, sp) for c in cats_order)
            line += f"{t:>{w_cell}}"
        print(line)

    print_matrix(
        "Số dòng theo [Loại ID] × [Người nói]",
        lambda c, s: cell_rows[(c, s)],
    )
    print_matrix(
        "Số ID khác nhau theo [Loại ID] × [Người nói]",
        lambda c, s: len(cell_ids[(c, s)]),
    )

    if args.out_csv:
        with open(args.out_csv, "w", newline="", encoding="utf-8") as out:
            w = csv.writer(out)
            w.writerow(["Loại_ID", "Người_nói", "n_dòng", "n_ID_khác_nhau"])
            for cat in cats_order:
                for sp in speakers:
                    n_r = cell_rows[(cat, sp)]
                    n_u = len(cell_ids[(cat, sp)])
                    if n_r or n_u:
                        w.writerow([cat, sp, n_r, n_u])
        print(f"\nĐã ghi: {args.out_csv}")


if __name__ == "__main__":
    main()
