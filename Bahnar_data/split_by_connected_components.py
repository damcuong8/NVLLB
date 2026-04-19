#!/usr/bin/env python3
"""
Tách tập dữ liệu bằng cách tìm các thành phần liên thông (connected components)
trên đồ thị đồng xuất hiện người nói.

Mỗi người nói là 1 nút. Nếu 2 người nói cùng xuất hiện trong 1 video (cùng base ID),
thì giữa họ có một cạnh.
"""
from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
from pathlib import Path


def base_video_id(row_id: str) -> str:
    if "_" not in row_id:
        return row_id
    head, tail = row_id.rsplit("_", 1)
    return head if tail.isdigit() else row_id


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Tìm connected components của người nói qua đồ thị đồng xuất hiện."
    )
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "speaker_clusters.csv",
        help="File speaker_clusters.csv",
    )
    ap.add_argument(
        "--ignore-speaker",
        type=int,
        default=-1,
        help="Bỏ qua speaker_id này (mặc định -1 = nhiễu)",
    )
    ap.add_argument(
        "--target-samples",
        type=int,
        default=3000,
        help="Mục tiêu số mẫu cần lấy cho tập Test",
    )
    args = ap.parse_args()

    vid_spks = defaultdict(set)
    vid_samples = Counter()

    with open(args.csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = (row.get("ID") or "").strip()
            if not rid:
                continue
            try:
                sid = int((row.get("speaker_id") or "0").strip())
            except ValueError:
                continue
            
            b = base_video_id(rid)
            vid_samples[b] += 1
            if sid != args.ignore_speaker:
                vid_spks[b].add(sid)

    # 1. Xây dựng đồ thị (Adjacency List)
    adj: defaultdict[int, set[int]] = defaultdict(set)
    for b, spks in vid_spks.items():
        spks_list = list(spks)
        # Đảm bảo nút tồn tại ngay cả khi degree = 0 (xuất hiện 1 mình)
        for s in spks_list:
            adj[s].add(s) 
            
        # Thêm cạnh giữa mọi cặp speaker cùng xuất hiện
        for i in range(len(spks_list)):
            for j in range(i + 1, len(spks_list)):
                u, v = spks_list[i], spks_list[j]
                adj[u].add(v)
                adj[v].add(u)

    # 2. Tìm Connected Components (Duyệt đồ thị)
    visited = set()
    components: list[set[int]] = []

    for node in adj.keys():
        if node not in visited:
            comp_nodes = set()
            q = [node]
            while q:
                curr = q.pop()
                if curr not in visited:
                    visited.add(curr)
                    comp_nodes.add(curr)
                    for neighbor in adj[curr]:
                        if neighbor not in visited:
                            q.append(neighbor)
            components.append(comp_nodes)

    # 3. Phân bổ Video vào Components
    # Ánh xạ từ node -> index của component
    node_to_comp = {}
    for i, comp in enumerate(components):
        for node in comp:
            node_to_comp[node] = i

    comp_vids = defaultdict(list)
    comp_samples = Counter()

    noise_only_vids = []
    noise_only_samples = 0

    for b, spks in vid_spks.items():
        if not spks:
            # Video chỉ chứa cụm -1
            noise_only_vids.append(b)
            noise_only_samples += vid_samples[b]
        else:
            # Thuộc về component của (các) speaker trong nó. 
            # Vì là connected component, TẤT CẢ speaker trong video này ĐỀU CÙNG 1 COMPONENT.
            s = next(iter(spks))
            c_idx = node_to_comp[s]
            comp_vids[c_idx].append(b)
            comp_samples[c_idx] += vid_samples[b]

    # 4. Sắp xếp và in kết quả
    print("=== PHÂN TÍCH ĐỒ THỊ ĐỒNG XUẤT HIỆN ===")
    print(f"Tổng số video gốc: {len(vid_spks)}")
    print(f"Video chỉ chứa nhiễu (-1): {len(noise_only_vids)} video | {noise_only_samples} mẫu")
    print(f"Tổng số cụm liên thông (Connected Components): {len(components)}\n")

    comp_stats = []
    for i, comp in enumerate(components):
        comp_stats.append((i, comp, len(comp_vids[i]), comp_samples[i]))

    # Sắp xếp theo số mẫu giảm dần
    comp_stats.sort(key=lambda x: x[3], reverse=True)

    print("Chi tiết các Components:")
    for i, comp, n_vids, n_samples in comp_stats:
        spks_str = ", ".join(str(s) for s in sorted(list(comp)))
        print(f" - Cụm {i}: {len(comp):2d} speakers [{spks_str:15s}] | {n_vids:4d} videos | {n_samples:6d} mẫu")

    # 5. Chọn component để được ~3000 mẫu
    print("\n=== LỰA CHỌN TẬP TEST (~3000 MẪU) ===")
    
    # Loại bỏ Giant Component (thường là cái đầu tiên, ôm > 90% data)
    small_comps = [c for c in comp_stats if c[3] < 100000]
    total_small = sum(c[3] for c in small_comps)
    
    if total_small < args.target_samples:
        print(f"CẢNH BÁO: Giant component (Cụm {comp_stats[0][0]}) ôm quá nhiều dữ liệu ({comp_stats[0][3]} mẫu).")
        print(f"Tất cả {len(small_comps)} cụm nhỏ còn lại gộp chung cũng CHỈ ĐƯỢC {total_small} mẫu.")
        print(f"-> KHÔNG THỂ LẤY ĐỦ {args.target_samples} MẪU nếu dùng nghiêm ngặt Connected Components!")
        print("-> Lý do: Người nói đan chéo nhau quá nhiều trong các video.")
        print("-> Giải pháp: Phải cho phép 'cắt cạnh đồ thị' (chấp nhận VỨT BỎ một số video) như cách làm trước đó.")
    else:
        # Nếu có đủ, thuật toán tham lam gom các cụm lại
        selected_comps = []
        accumulated = 0
        for c in small_comps:
            if accumulated + c[3] <= args.target_samples + 500: # Cho phép lố 500
                selected_comps.append(c)
                accumulated += c[3]
                
        print(f"Có thể chọn {len(selected_comps)} cụm để đạt {accumulated} mẫu.")
        for i, comp, n_vids, n_samples in selected_comps:
            print(f" + Lấy Cụm {i} ({n_samples} mẫu)")


if __name__ == "__main__":
    main()