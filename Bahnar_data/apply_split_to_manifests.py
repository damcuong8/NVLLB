#!/usr/bin/env python3
import csv
import sys
import argparse
from pathlib import Path
from collections import defaultdict, Counter

sys.path.append(str(Path(__file__).parent.parent))

from filter_videos_by_speaker_rarity import base_video_id, load_rows
from split_dataset_by_speakers import (
    partition_videos,
    run_val_test_from_pool,
    DEFAULT_TEST_SPEAKERS
)

def main():
    base_dir = Path(__file__).parent
    cluster_csv = base_dir / "final_dataset" / "speaker_clusters.csv"
    manifest_dir = base_dir / "final_dataset" / "manifest_csv"
    
    out_dir = base_dir / "final_dataset" / "split_results"
    out_dir.mkdir(parents=True, exist_ok=True)
    
    out_train = out_dir / "train_split.csv"
    out_val = out_dir / "val_split.csv"
    out_test = out_dir / "test_split.csv"
    out_temp = out_dir / "temp.csv"
    
    print("1. Tải speaker clusters...")
    _rows, _global_counts, speakers_by_base = load_rows(cluster_csv)
    
    # Map ID segment -> speaker_id (int)
    segment_to_spk = {}
    vid_spks = defaultdict(set)
    vid_samples = Counter()
    ignore_speaker = -1
    
    for rid, s in _rows:
        segment_to_spk[rid] = s
        b = base_video_id(rid)
        vid_samples[b] += 1
        if s != ignore_speaker:
            vid_spks[b].add(s)
            
    # Giả lập args
    class Args:
        csv_path = cluster_csv
        pool_speakers = DEFAULT_TEST_SPEAKERS
        ignore_speaker = -1
        val_test_strategy = "balance-samples"
        include_noise_if_pool_video = True
        manifest_dirs = []
        out_val_speakers_txt = None
        out_test_speakers_txt = None
        val_ratio = 0.48
        
    args = Args()
    
    test_speakers = set(DEFAULT_TEST_SPEAKERS)
    test_vids, train_vids, discarded_vids = partition_videos(vid_spks, test_speakers, vid_samples)
    
    val_spk, test_spk = run_val_test_from_pool(args, allowed_bases=set(test_vids))
    
    val_vids, test_vids_final, discarded_vt_vids = partition_videos(
        {b: vid_spks[b] for b in test_vids},
        val_spk,
        vid_samples
    )
    
    train_vids_set = set(train_vids)
    discarded_vids_set = set(discarded_vids)
    val_vids_set = set(val_vids)
    test_vids_final_set = set(test_vids_final)
    discarded_vt_vids_set = set(discarded_vt_vids)
    
    # Bắt đầu đọc manifest
    print(f"2. Quét các file CSV trong {manifest_dir}...")
    
    train_rows = []
    val_rows = []
    test_rows = []
    temp_rows = []
    
    fieldnames = None
    
    for csv_file in sorted(manifest_dir.glob("*.csv")):
        with open(csv_file, newline="", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            if fieldnames is None:
                fieldnames = reader.fieldnames
            
            for row in reader:
                rid = row.get("ID", "").strip()
                if not rid:
                    continue
                
                b = base_video_id(rid)
                
                # Lấy speaker_id trực tiếp từ file manifest (tiền tố yt_)
                s_str = row.get("speaker_id", "").strip()
                if s_str.startswith("yt_"):
                    try:
                        s = int(s_str.replace("yt_", ""))
                    except ValueError:
                        s = ignore_speaker
                else:
                    s = ignore_speaker
                
                # Phân loại segment
                if b in val_vids_set:
                    val_rows.append(row)
                elif b in test_vids_final_set:
                    test_rows.append(row)
                elif b in discarded_vt_vids_set:
                    # Video bị loại do lẫn Val và Test -> Cứu Test, vứt Val vào temp
                    if s in val_spk:
                        temp_rows.append(row)
                    else:
                        test_rows.append(row)
                elif b in train_vids_set:
                    train_rows.append(row)
                elif b in discarded_vids_set:
                    # Video bị loại do lẫn Train và Test gốc -> Cứu Train, vứt Test vào temp
                    if s in test_speakers:
                        temp_rows.append(row)
                    else:
                        train_rows.append(row)  # Cứu vào Train
                else:
                    # Không thuộc nhóm nào (ví dụ Kinh Thánh), mặc định cho vào train
                    train_rows.append(row)
                    
    print(f"3. Ghi kết quả ra {out_dir}...")
    
    def write_csv(path, rows):
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(rows)
        print(f"  - {path.name}: {len(rows)} mẫu")
        
    write_csv(out_train, train_rows)
    write_csv(out_val, val_rows)
    write_csv(out_test, test_rows)
    write_csv(out_temp, temp_rows)
    
    print("\nHoàn tất!")

if __name__ == "__main__":
    main()
