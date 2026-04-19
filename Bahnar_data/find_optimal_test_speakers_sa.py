#!/usr/bin/env python3
"""
Sử dụng thuật toán Multi-start Hill Climbing (Leo đồi đa điểm) để tìm tổ hợp
nhóm người nói (speaker_ids) làm tập Test tối ưu nhất sao cho:
1. Số lượng mẫu (sub-videos) của tập Test nằm gần mục tiêu (ví dụ: ~3000 mẫu).
2. Số lượng mẫu bị vứt bỏ (discarded samples) là NHỎ NHẤT CÓ THỂ.

Thuật toán này sẽ chạy qua nhiều điểm khởi tạo ngẫu nhiên, ở mỗi điểm nó sẽ
liên tục thử thêm/bớt từng người nói để tìm ra đỉnh cục bộ (local optimum).
Chạy càng nhiều điểm (restarts), cơ hội tìm thấy kết quả tối ưu toàn cục càng cao.
"""
from __future__ import annotations

import argparse
import csv
import time
import random
from collections import Counter, defaultdict
from pathlib import Path

from filter_videos_by_speaker_rarity import (
    base_video_id,
    build_base_video_audio_seconds,
    format_duration_hms,
)


def evaluate_combination(
    comb: set[int],
    vid_spks: dict[str, set[int]],
    vid_samples: dict[str, int],
    vid_seconds: dict[str, float] | None = None,
) -> tuple[int, int, float, float]:
    """Tính số mẫu và tổng giây audio (theo video gốc) cho Test và phần bị loại."""
    test_samples = 0
    discarded_samples = 0
    test_sec = 0.0
    discarded_sec = 0.0
    vs = vid_seconds or {}
    for b, spks in vid_spks.items():
        if len(spks) == 0:
            continue
        sec_b = vs.get(b, 0.0)
        if spks.issubset(comb):
            test_samples += vid_samples[b]
            test_sec += sec_b
        elif spks.intersection(comb):
            discarded_samples += vid_samples[b]
            discarded_sec += sec_b
    return test_samples, discarded_samples, test_sec, discarded_sec


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tìm tổ hợp Test tối ưu bằng thuật toán Multi-start Hill Climbing."
    )
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "speaker_clusters.csv",
        help="Đường dẫn đến file speaker_clusters.csv",
    )
    ap.add_argument(
        "--target-samples",
        type=int,
        default=3000,
        help="Số lượng mẫu mục tiêu cho tập Test (mặc định: 3000)",
    )
    ap.add_argument(
        "--tolerance",
        type=int,
        default=200,
        help="Khoảng dung sai cho phép so với mục tiêu (mặc định: ±200 mẫu)",
    )
    ap.add_argument(
        "--restarts",
        type=int,
        default=200,
        help="Số lần khởi tạo lại thuật toán. Càng lớn càng dễ tìm kết quả tốt (mặc định: 200)",
    )
    ap.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed (mặc định: 42)",
    )
    ap.add_argument(
        "--manifest-dirs",
        type=Path,
        nargs="*",
        default=None,
        metavar="DIR",
        help=(
            "Thư mục manifest (cột ID, Audio_path): ffprobe để cộng thời lượng audio "
            "theo video gốc; in kèm giờ cho các tổ hợp tốt nhất (chậm hơn lần đầu)."
        ),
    )
    args = ap.parse_args()

    random.seed(args.seed)
    start_time = time.time()

    print(f"Đang tải dữ liệu từ {args.csv_path}...")
    vid_spks: defaultdict[str, set[int]] = defaultdict(set)
    vid_samples: Counter[str] = Counter()

    with open(args.csv_path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rid = (row.get("ID") or "").strip()
            if not rid:
                continue
            try:
                sid = int((row.get("speaker_id") or "0").strip())
            except ValueError:
                continue
            
            b = base_video_id(rid)
            vid_samples[b] += 1
            if sid != -1:  # Bỏ qua cụm nhiễu -1
                vid_spks[b].add(sid)

    speakers_set = set()
    for spks in vid_spks.values():
        speakers_set.update(spks)
    speakers = list(speakers_set)

    if not speakers:
        print("Không tìm thấy speaker_id hợp lệ nào!")
        return

    vid_seconds: dict[str, float] | None = None
    if args.manifest_dirs:
        dirs = [p for p in args.manifest_dirs if p.is_dir()]
        if not dirs:
            print("Cảnh báo: --manifest-dirs không có thư mục hợp lệ, bỏ qua thời lượng audio.")
        else:
            print(f"Đang ffprobe thời lượng theo manifest ({', '.join(str(p) for p in dirs)})...")
            vid_seconds, meta = build_base_video_audio_seconds(args.csv_path, dirs)
            print(
                f"  Dòng cluster: {meta['n_cluster_rows']}, "
                f"có duration >0: {meta['n_with_positive_duration']}, "
                f"thiếu path manifest: {meta['n_missing_manifest_path']}, "
                f"ffprobe lỗi: {meta['n_paths_ffprobe_failed']}"
            )

    print(f"Tổng cộng có {len(speakers)} người nói.")
    print(f"Bắt đầu Multi-start Hill Climbing với {args.restarts} vòng restarts...")
    print(f"Mục tiêu: {args.target_samples} ± {args.tolerance} mẫu.\n")

    # Hàm tính điểm (càng nhỏ càng tốt)
    # Ưu tiên 1: Đạt target (nếu lệch xa thì phạt rất nặng)
    # Ưu tiên 2: Số mẫu discarded càng nhỏ càng tốt
    def get_score(t: int, d: int) -> float:
        penalty = abs(t - args.target_samples) * 5
        if t < args.target_samples - args.tolerance or t > args.target_samples + args.tolerance:
            penalty += 1000000
        return penalty + d

    results = set()
    best_overall_d = float('inf')

    for restart in range(args.restarts):
        # 1. Khởi tạo ngẫu nhiên một tổ hợp (từ 1 đến 15 người nói)
        k = random.randint(1, min(15, len(speakers)))
        curr_comb = set(random.sample(speakers, k))
        curr_t, curr_d, _, _ = evaluate_combination(
            curr_comb, vid_spks, vid_samples, vid_seconds
        )
        curr_score = get_score(curr_t, curr_d)

        # 2. Leo đồi (Local Search)
        improved = True
        while improved:
            improved = False
            # Quét qua tất cả lân cận bằng cách thử lật (thêm/bớt) từng người nói
            for s in speakers:
                neighbor = set(curr_comb)
                if s in neighbor:
                    neighbor.remove(s)
                else:
                    neighbor.add(s)
                
                if not neighbor:
                    continue
                
                t, d, _, _ = evaluate_combination(
                    neighbor, vid_spks, vid_samples, vid_seconds
                )
                score = get_score(t, d)
                
                if score < curr_score:
                    curr_score = score
                    curr_comb = neighbor
                    curr_t = t
                    curr_d = d
                    improved = True
                    
        # 3. Lưu lại kết quả nếu nó rơi vào khoảng dung sai an toàn
        if args.target_samples - args.tolerance <= curr_t <= args.target_samples + args.tolerance:
            results.add((frozenset(curr_comb), curr_t, curr_d))
            if curr_d < best_overall_d:
                best_overall_d = curr_d
                _, _, ts, ds = evaluate_combination(
                    curr_comb, vid_spks, vid_samples, vid_seconds
                )
                extra = ""
                if vid_seconds is not None:
                    extra = f" | Audio test: {format_duration_hms(ts)} | Audio loại: {format_duration_hms(ds)}"
                print(
                    f"[Vòng {restart+1:3d}] Test: {curr_t} mẫu | Loại: {curr_d} mẫu{extra} | "
                    f"Speakers: {sorted(list(curr_comb))}"
                )
                
        if (restart + 1) % 50 == 0:
            print(f"  ... Đã chạy {restart + 1}/{args.restarts} vòng.")

    # 4. Sắp xếp kết quả theo discarded tăng dần
    sorted_results = sorted(list(results), key=lambda x: x[2])

    print(f"\n=== KẾT QUẢ TỐT NHẤT (Chạy mất {time.time() - start_time:.1f} giây) ===")
    if not sorted_results:
        print("Không tìm thấy tổ hợp nào thỏa mãn giới hạn mẫu. Hãy tăng --tolerance hoặc --restarts.")
    else:
        for i, (c_fset, t, d) in enumerate(sorted_results[:10]):
            spks_list = sorted(list(c_fset))
            _, _, ts, ds = evaluate_combination(
                set(c_fset), vid_spks, vid_samples, vid_seconds
            )
            if vid_seconds is not None:
                print(
                    f"Top {i+1}: {t} mẫu Test ({format_duration_hms(ts)}) | "
                    f"{d} mẫu loại ({format_duration_hms(ds)}) | Speakers: {spks_list}"
                )
            else:
                print(
                    f"Top {i+1}: {t} mẫu Test | {d} mẫu bị vứt bỏ | Speakers: {spks_list}"
                )
            
        print("\n-> Bạn có thể copy danh sách Speakers của Top 1")
        print("-> và đưa vào dòng lệnh của script `split_dataset_by_speakers.py` như sau:")
        best_spks = " ".join(str(s) for s in sorted_results[0][0])
        print(f"python3 split_dataset_by_speakers.py --test-speakers {best_spks}")

if __name__ == "__main__":
    main()
