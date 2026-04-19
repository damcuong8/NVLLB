#!/usr/bin/env python3
"""
Tách tập dữ liệu thành Train và Test hoàn toàn độc lập về người nói.
- Chọn một nhóm các speaker_id (trừ cụm nhiễu -1) làm nhóm Test.
- Test set: Các video GỐC mà TẤT CẢ các cụm speaker (khác -1) đều thuộc nhóm Test.
- Train set: Các video GỐC mà KHÔNG CÓ cụm speaker nào thuộc nhóm Test.
- Discarded (Bị loại): Các video GỐC chứa CẢ người nói thuộc nhóm Test VÀ người nói không thuộc nhóm Test (buộc phải loại để đảm bảo 2 tập hoàn toàn tách biệt).

Chế độ phụ --val-test-from-pool: trong cùng một pool N người nói (mặc định 6 ID),
chia Val | Test không trùng speaker. N lẻ: Test nhiều hơn Val một người; cân bằng
mẫu/giây: nếu nhiều cách cùng chênh nhỏ nhất thì chọn tổng Test > Val.
Mặc định gồm cả segment speaker=-1 nếu cùng video gốc với ít nhất một speaker
trong pool (--include-noise-if-pool-video); trọng số chia Val|Test chỉ dùng các
speaker trong pool, nhiễu in riêng.
"""
from __future__ import annotations

import argparse
import csv
import itertools
from collections import Counter, defaultdict
from pathlib import Path

from filter_videos_by_speaker_rarity import (
    base_video_id,
    build_base_video_audio_seconds,
    collect_manifest_paths_for_segment_ids,
    ffprobe_duration_seconds,
    format_duration_hms,
    load_rows,
)

DEFAULT_TEST_SPEAKERS = [2, 4, 5, 8, 12, 13, 14, 16, 17, 18, 20, 22, 25, 27, 28, 29, 30, 31, 32, 33, 41, 42, 48]


def partition_videos(
    vid_spks: dict[str, set[int]],
    test_speakers: set[int],
    vid_samples: dict[str, int],
) -> tuple[list[str], list[str], list[str]]:
    test_vids = []
    train_vids = []
    discarded_vids = []

    for b, spks in vid_spks.items():
        if len(spks) == 0:
            train_vids.append(b)
        elif spks.issubset(test_speakers):
            test_vids.append(b)
        elif spks.intersection(test_speakers):
            discarded_vids.append(b)
        else:
            train_vids.append(b)

    return test_vids, train_vids, discarded_vids


def segment_rows_for_speaker_pool(
    cluster_csv: Path,
    speaker_pool: set[int],
    ignore_speaker: int,
    *,
    include_noise_if_pool_video: bool = True,
    allowed_bases: set[str] | None = None,
) -> list[tuple[str, int]]:
    """
    Các dòng cluster: (ID segment, speaker_id).
    - Luôn gồm segment có speaker_id thuộc speaker_pool.
    - Nếu include_noise_if_pool_video: thêm segment speaker=ignore_speaker (-1)
      khi cùng video gốc (base_video_id) với ít nhất một segment có speaker trong pool.
    """
    bases_with_pool_speaker: set[str] = set()
    with open(cluster_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "ID" not in (reader.fieldnames or []) or "speaker_id" not in (reader.fieldnames or []):
            raise SystemExit("CSV cần cột ID và speaker_id")
        for row in reader:
            rid = (row.get("ID") or "").strip()
            if not rid:
                continue
            try:
                sid = int((row.get("speaker_id") or "0").strip())
            except ValueError:
                continue
            b = base_video_id(rid)
            if allowed_bases is not None and b not in allowed_bases:
                continue
            if sid != ignore_speaker and sid in speaker_pool:
                bases_with_pool_speaker.add(b)

    rows: list[tuple[str, int]] = []
    with open(cluster_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if "ID" not in (reader.fieldnames or []) or "speaker_id" not in (reader.fieldnames or []):
            raise SystemExit("CSV cần cột ID và speaker_id")
        for row in reader:
            rid = (row.get("ID") or "").strip()
            if not rid:
                continue
            try:
                sid = int((row.get("speaker_id") or "0").strip())
            except ValueError:
                continue
            b = base_video_id(rid)
            if allowed_bases is not None and b not in allowed_bases:
                continue
            if sid in speaker_pool:
                rows.append((rid, sid))
            elif (
                include_noise_if_pool_video
                and sid == ignore_speaker
                and b in bases_with_pool_speaker
            ):
                rows.append((rid, sid))
    return rows


def speaker_sample_counts_for_pool(
    cluster_csv: Path,
    speaker_pool: set[int],
    ignore_speaker: int,
    *,
    include_noise_if_pool_video: bool = True,
    allowed_bases: set[str] | None = None,
) -> dict[int, int]:
    rows = segment_rows_for_speaker_pool(
        cluster_csv,
        speaker_pool,
        ignore_speaker,
        include_noise_if_pool_video=include_noise_if_pool_video,
        allowed_bases=allowed_bases,
    )
    return dict(Counter(sid for _, sid in rows))


def speaker_audio_seconds_for_pool(
    cluster_csv: Path,
    manifest_dirs: list[Path],
    speaker_pool: set[int],
    ignore_speaker: int,
    *,
    include_noise_if_pool_video: bool = True,
    allowed_bases: set[str] | None = None,
) -> tuple[dict[int, float], dict[str, int]]:
    rows = segment_rows_for_speaker_pool(
        cluster_csv,
        speaker_pool,
        ignore_speaker,
        include_noise_if_pool_video=include_noise_if_pool_video,
        allowed_bases=allowed_bases,
    )
    segment_ids = {rid for rid, _ in rows}
    id_to_path = collect_manifest_paths_for_segment_ids(manifest_dirs, segment_ids)
    path_dur: dict[Path, float] = {}
    for p in set(id_to_path.values()):
        if not p or not p.name:
            continue
        d = ffprobe_duration_seconds(p)
        path_dur[p] = d if d is not None else 0.0

    sec_by_spk: dict[int, float] = defaultdict(float)
    n_missing_path = 0
    for rid, sid in rows:
        p = id_to_path.get(rid)
        if not p or not p.name:
            n_missing_path += 1
            continue
        sec_by_spk[sid] += path_dur.get(p, 0.0)

    n_noise = sum(1 for _, sid in rows if sid == ignore_speaker)
    meta = {
        "n_rows": len(rows),
        "n_noise_rows": n_noise,
        "n_missing_manifest_path": n_missing_path,
    }
    return dict(sec_by_spk), meta


def split_pool_by_ratio(
    speaker_ids: list[int],
    weight: dict[int, float],
    val_ratio: float = 0.48,
) -> tuple[set[int], set[int]]:
    """
    Chia pool thành Val và Test sao cho:
    1. Số lượng người nói của Val bám sát tỉ lệ val_ratio (ví dụ 25% của 23 người là ~6 người).
    2. Tỉ trọng (số mẫu / thời lượng) của Val bám sát val_ratio nhất có thể.
    """
    n = len(speaker_ids)
    if n < 2:
        raise SystemExit(f"Cần ít nhất 2 speaker, hiện có {n}")
    
    pool_set = set(speaker_ids)
    total_w = sum(weight.get(s, 0.0) for s in speaker_ids)
    target_val_w = total_w * val_ratio
    
    # Cố định số lượng người nói cho Val theo đúng val_ratio
    k_val = int(round(n * val_ratio))
    if k_val < 1:
        k_val = 1
    elif k_val >= n:
        k_val = n - 1
        
    best_diff = float("inf")
    best: tuple[set[int], set[int]] | None = None
    
    # Tối ưu hóa: tính sẵn tuple (speaker, weight) để loop nhanh (< 0.1s)
    items = [(s, weight.get(s, 0.0)) for s in sorted(speaker_ids)]
    
    for comb in itertools.combinations(items, k_val):
        sv = sum(w for _, w in comb)
        
        diff = abs(sv - target_val_w)
        if diff < best_diff:
            best_diff = diff
            val_s = {s for s, _ in comb}
            best = (val_s, pool_set - val_s)
            
    assert best is not None
    return best


def split_pool_equal_order(speaker_ids: list[int]) -> tuple[set[int], set[int]]:
    """ID sắp tăng dần: Val = nửa đầu, Test = nửa sau. N lẻ thì Test nhiều hơn Val một người."""
    s = sorted(speaker_ids)
    n = len(s)
    if n < 2:
        raise SystemExit(f"Cần ít nhất 2 speaker, hiện có {n}")
    k_val = n // 2
    return set(s[:k_val]), set(s[k_val:])


def run_val_test_from_pool(args: argparse.Namespace, allowed_bases: set[str] | None = None) -> tuple[set[int], set[int]]:
    pool = set(args.pool_speakers)
    speaker_list = sorted(pool)
    inc = args.include_noise_if_pool_video

    if args.val_test_strategy == "equal3":
        val_spk, test_spk = split_pool_equal_order(speaker_list)
        counts = speaker_sample_counts_for_pool(
            args.csv_path, pool, args.ignore_speaker, include_noise_if_pool_video=inc, allowed_bases=allowed_bases
        )
        weight = {s: float(counts.get(s, 0)) for s in speaker_list}
        noise_n = int(counts.get(args.ignore_speaker, 0))
        noise_sec = 0.0
        metric = "số mẫu (segment trong cluster, chỉ để tham khảo)"
    elif args.val_test_strategy == "balance-samples":
        counts = speaker_sample_counts_for_pool(
            args.csv_path, pool, args.ignore_speaker, include_noise_if_pool_video=inc, allowed_bases=allowed_bases
        )
        weight = {s: float(counts.get(s, 0)) for s in speaker_list}
        noise_n = int(counts.get(args.ignore_speaker, 0))
        noise_sec = 0.0
        val_spk, test_spk = split_pool_by_ratio(speaker_list, weight, args.val_ratio)
        metric = f"số mẫu cluster (mục tiêu Val {args.val_ratio*100:.0f}%)"
    else:
        dirs = [p for p in args.manifest_dirs if p.is_dir()]
        if not dirs:
            raise SystemExit("balance-duration cần ít nhất một thư mục manifest hợp lệ (--manifest-dirs).")
        w, meta = speaker_audio_seconds_for_pool(
            args.csv_path,
            dirs,
            pool,
            args.ignore_speaker,
            include_noise_if_pool_video=inc,
            allowed_bases=allowed_bases,
        )
        weight = {s: float(w.get(s, 0.0)) for s in speaker_list}
        noise_n = int(meta.get("n_noise_rows", 0))
        noise_sec = float(w.get(args.ignore_speaker, 0.0))
        val_spk, test_spk = split_pool_by_ratio(speaker_list, weight, args.val_ratio)
        metric = f"thời lượng audio (mục tiêu Val {args.val_ratio*100:.0f}%)"

    total_w = sum(weight.values())
    v_w = sum(weight[s] for s in val_spk)
    t_w = sum(weight[s] for s in test_spk)

    print("\n=== Chia pool người nói → Val | Test (không trùng speaker) ===")
    print(f"Pool      : {speaker_list}")
    print(f"Chiến lược: {args.val_test_strategy} ({metric})")
    print(f"Val       : {sorted(val_spk)}")
    print(f"Test      : {sorted(test_spk)}")
    print("\nTrọng số theo từng speaker (dùng để chia Val|Test):")
    for s in speaker_list:
        print(f"  speaker {s}: {weight[s]:.2f}")
    if inc and noise_n > 0:
        if args.val_test_strategy == "balance-duration":
            print(
                f"  speaker {args.ignore_speaker} (nhiễu, cùng video gốc với pool): "
                f"{noise_n} mẫu  |  {noise_sec:.2f}s  ~  {format_duration_hms(noise_sec)}"
            )
        else:
            print(
                f"  speaker {args.ignore_speaker} (nhiễu, cùng video gốc với pool): {noise_n} mẫu"
            )
    pool_line = f"\nTổng pool (chỉ speaker trong pool) : {total_w:.2f}"
    if args.val_test_strategy == "balance-duration":
        pool_line += f"  |  {format_duration_hms(total_w)}"
    print(pool_line)
    if inc and noise_n > 0:
        if args.val_test_strategy == "balance-duration":
            print(
                f"Tổng pool + nhiễu cùng video      : {total_w + noise_sec:.2f}s  |  "
                f"{format_duration_hms(total_w + noise_sec)}"
            )
        else:
            print(f"Tổng pool + nhiễu cùng video      : {total_w + noise_n:.0f} mẫu")
    print(f"Tổng Val  : {v_w:.2f}")
    print(f"Tổng Test : {t_w:.2f}")
    if args.val_test_strategy == "balance-duration":
        print(
            f"(Dòng cluster pool: {meta['n_rows']}, thiếu path manifest: {meta['n_missing_manifest_path']})"
        )
        print(f"Val (HMS) : {format_duration_hms(v_w)}")
        print(f"Test (HMS): {format_duration_hms(t_w)}")

    if args.out_val_speakers_txt:
        args.out_val_speakers_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_val_speakers_txt, "w", encoding="utf-8") as f:
            for s in sorted(val_spk):
                f.write(f"{s}\n")
        print(f"\nĐã ghi Val speaker IDs: {args.out_val_speakers_txt}")
    if args.out_test_speakers_txt:
        args.out_test_speakers_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_test_speakers_txt, "w", encoding="utf-8") as f:
            for s in sorted(test_spk):
                f.write(f"{s}\n")
        print(f"Đã ghi Test speaker IDs: {args.out_test_speakers_txt}")
    
    return val_spk, test_spk


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Chia tập video Train/Test độc lập người nói; hoặc chia pool Test→Val/Test."
    )
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "speaker_clusters.csv",
        help="File speaker_clusters.csv",
    )
    ap.add_argument(
        "--test-speakers",
        type=int,
        nargs="*",
        default=None,
        metavar="ID",
        help=(
            f"Danh sách speaker_id cho tập Test (mặc định {len(DEFAULT_TEST_SPEAKERS)} ID trong script). "
            "Có thể ghi --test-speakers không kèm số để dùng mặc định. "
            "Với --val-test-from-pool hãy dùng --pool-speakers (cùng quy ước)."
        ),
    )
    ap.add_argument(
        "--ignore-speaker",
        type=int,
        default=-1,
        help="Bỏ qua speaker_id này khi đánh giá (mặc định -1 = nhiễu)",
    )
    ap.add_argument(
        "--out-test-txt",
        type=Path,
        default=None,
        help="Ghi danh sách video gốc Test ra file",
    )
    ap.add_argument(
        "--out-train-txt",
        type=Path,
        default=None,
        help="Ghi danh sách video gốc Train ra file",
    )
    ap.add_argument(
        "--stats-from-csv-dirs",
        type=Path,
        nargs="*",
        default=None,
        metavar="DIR",
        help=(
            "Thư mục manifest (cột ID, Audio_path). "
            "Chỉ ffprobe các segment thuộc video Test; in tổng thời lượng Test (giây nguyên)."
        ),
    )
    ap.add_argument(
        "--val-test-from-pool",
        action="store_true",
        help="Chỉ chia pool speaker thành Val và Test (không chạy Train/Test video).",
    )
    ap.add_argument(
        "--pool-speakers",
        type=int,
        nargs="*",
        default=None,
        metavar="ID",
        help=(
            "Pool speaker khi dùng --val-test-from-pool (mặc định giống --test-speakers). "
            "Có thể ghi --pool-speakers không kèm số để dùng mặc định."
        ),
    )
    ap.add_argument(
        "--val-test-strategy",
        choices=("equal3", "balance-samples", "balance-duration"),
        default="balance-duration",
        help=(
            "equal3: Val = nửa đầu ID sắp xếp, Test = nửa sau (N lẻ thì Test nhiều hơn Val 1 người). "
            "balance-samples: tối ưu |mẫu Val - mẫu Test|; hòa thì tổng Test > Val. "
            "balance-duration: tối ưu |giây Val - giây Test|; hòa thì Test > Val (cần --manifest-dirs)."
        ),
    )
    ap.add_argument(
        "--val-ratio",
        type=float,
        default=0.3,
        help="Tỉ lệ trọng số dành cho tập Val so với tổng Val+Test (mặc định 0.3 tức là Val 30%, Test 70%). Chỉ dùng khi strategy = balance-*.",
    )
    ap.add_argument(
        "--manifest-dirs",
        type=Path,
        nargs="*",
        default=None,
        metavar="DIR",
        help="Thư mục chứa manifest *.csv (ID, Audio_path) cho balance-duration.",
    )
    ap.add_argument(
        "--out-val-speakers-txt",
        type=Path,
        default=None,
        help="Ghi mỗi dòng một speaker_id Val",
    )
    ap.add_argument(
        "--out-test-speakers-txt",
        type=Path,
        default=None,
        help="Ghi mỗi dòng một speaker_id Test (nhánh con của pool)",
    )
    ap.add_argument(
        "--include-noise-if-pool-video",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Chỉ với --val-test-from-pool: gồm segment ignore-speaker (mặc định -1) "
            "khi cùng video gốc với ít nhất một speaker trong pool. Tắt: --no-include-noise-if-pool-video."
        ),
    )
    args = ap.parse_args()

    if not args.test_speakers:
        args.test_speakers = list(DEFAULT_TEST_SPEAKERS)
    if not args.pool_speakers:
        args.pool_speakers = list(DEFAULT_TEST_SPEAKERS)

    _rows, _global_counts, speakers_by_base = load_rows(args.csv_path)

    vid_spks = defaultdict(set)
    vid_samples = Counter()
    for b, s in _rows:
        vid_samples[b] += 1
        if s != args.ignore_speaker:
            vid_spks[b].add(s)

    test_speakers = set(args.test_speakers)

    test_vids, train_vids, discarded_vids = partition_videos(vid_spks, test_speakers, vid_samples)

    t_samp = sum(vid_samples[b] for b in test_vids)
    tr_samp = sum(vid_samples[b] for b in train_vids)
    d_samp = sum(vid_samples[b] for b in discarded_vids)
    
    # --- CỨU DATA TỪ DISCARDED VIDS VÀO TRAIN ---
    salvaged_train_samples = 0
    discarded_test_samples = 0
    # Đếm số segment của từng video discarded thuộc nhóm nào
    for b in discarded_vids:
        # Những segment không thuộc Test sẽ cứu vào Train
        for _, s in _rows:
            if base_video_id(_) == b:
                if s in test_speakers:
                    discarded_test_samples += 1
                else:
                    salvaged_train_samples += 1
    
    tr_samp_salvaged = tr_samp + salvaged_train_samples

    print("\n=== Phân chia tập dữ liệu (Độc lập Người nói) ===")
    print(f"Cụm Test: {sorted(list(test_speakers))}")
    print(f"Test      : {t_samp} mẫu (từ {len(test_vids)} video gốc)")
    print(f"Train gốc : {tr_samp} mẫu (từ {len(train_vids)} video gốc)")
    print(f"Bị loại   : {d_samp} mẫu (từ {len(discarded_vids)} video gốc - chứa cả người của Test và Train)")
    print(f"  -> Cứu vào Train: {salvaged_train_samples} mẫu (những segment không thuộc Test)")
    print(f"  -> Vứt bỏ hẳn   : {discarded_test_samples} mẫu (thuộc người nói Test nhưng dính video hỗn hợp)")
    print(f"Tổng Train thực tế: {tr_samp_salvaged} mẫu")
    print(f"Tổng cộng : {t_samp + tr_samp_salvaged + discarded_test_samples} mẫu")

    if args.val_test_from_pool:
        if args.manifest_dirs is None:
            args.manifest_dirs = []
        print("\n" + "="*60)
        
        # Gọi chia Val/Test nhưng chỉ cho phép các segment thuộc test_vids
        val_spk, test_spk = run_val_test_from_pool(args, allowed_bases=set(test_vids))
        
        # Tách tiếp test_vids thành 3 nhánh con (Val video, Test video final, Bị loại do chứa cả 2)
        val_vids, test_vids_final, discarded_vt_vids = partition_videos(
            {b: vid_spks[b] for b in test_vids},
            val_spk,
            vid_samples
        )
        
        # --- CỨU DATA TỪ DISCARDED_VT VIDS VÀO TEST ---
        salvaged_test_samples = 0
        discarded_val_samples = 0
        for b in discarded_vt_vids:
            for rid, s in _rows:
                if base_video_id(rid) == b:
                    if s in val_spk:
                        discarded_val_samples += 1
                    else:
                        salvaged_test_samples += 1
        
        v_samp = sum(vid_samples[b] for b in val_vids)
        t_samp_final = sum(vid_samples[b] for b in test_vids_final)
        d_vt_samp = sum(vid_samples[b] for b in discarded_vt_vids)
        
        t_samp_salvaged = t_samp_final + salvaged_test_samples
        
        print("\n=== Phân chia video Test gốc → Val | Test ===")
        print(f"Val video : {v_samp} mẫu (từ {len(val_vids)} video gốc)")
        print(f"Test video: {t_samp_final} mẫu (từ {len(test_vids_final)} video gốc)")
        print(f"Bị loại   : {d_vt_samp} mẫu (từ {len(discarded_vt_vids)} video gốc - chứa cả người của Val và Test)")
        print(f"  -> Cứu vào Test: {salvaged_test_samples} mẫu (những segment không thuộc Val)")
        print(f"  -> Vứt bỏ hẳn  : {discarded_val_samples} mẫu (thuộc người nói Val nhưng dính video hỗn hợp)")
        print(f"Tổng Test thực tế: {t_samp_salvaged} mẫu")

    if args.stats_from_csv_dirs:
        dirs = [p for p in args.stats_from_csv_dirs if p.is_dir()]
        if dirs:
            print("\n--- Thời lượng audio tập Test (ffprobe, chỉ segment thuộc Test) ---")
            base_sec, meta = build_base_video_audio_seconds(
                args.csv_path, dirs, only_base_videos=set(test_vids)
            )
            t_sec = sum(base_sec.get(b, 0.0) for b in test_vids)
            t_sec_int = int(round(t_sec))
            print(f"Test: {t_sec_int} giây (tổng nguyên)  |  quy đổi: {format_duration_hms(float(t_sec_int))}")
            print(
                f"(Segment Test trong cluster: {meta['n_cluster_rows']}, "
                f"có duration>0: {meta['n_with_positive_duration']}, "
                f"thiếu path manifest: {meta['n_missing_manifest_path']}, "
                f"ffprobe lỗi: {meta['n_paths_ffprobe_failed']})"
            )
        else:
            print("\nCảnh báo: --stats-from-csv-dirs không có thư mục hợp lệ.")

    if args.out_test_txt:
        args.out_test_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_test_txt, "w", encoding="utf-8") as f:
            for b in test_vids:
                f.write(b + "\n")
        print(f"\nĐã ghi Test video IDs: {args.out_test_txt}")

    if args.out_train_txt:
        args.out_train_txt.parent.mkdir(parents=True, exist_ok=True)
        # Vì train bây giờ có cứu thêm segment, ta xuất file csv mẫu Train (hoặc txt segment)
        # nhưng để tương thích args cũ, ta in base video.
        with open(args.out_train_txt, "w", encoding="utf-8") as f:
            for b in train_vids:
                f.write(b + "\n")
        print(f"Đã ghi Train video IDs (thuần): {args.out_train_txt}")
        print("LƯU Ý: Những segment 'cứu' từ video hỗn hợp không nằm trong file txt này. Nếu muốn ghi danh sách segment, vui lòng sửa code ghi output_csv.")

if __name__ == "__main__":
    main()
