#!/usr/bin/env python3
"""
Lọc video gốc: giữ những video mà mọi cụm speaker_id (trừ nhiễu -1) có tổng số mẫu
(sub-video = dòng CSV) toàn dataset không vượt ngưỡng (mặc định 1500).

ID dạng {ten_video}_{index} — video gốc = phần trước _ cuối cùng nếu hậu tố là số.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
from collections import Counter, defaultdict
from pathlib import Path


def base_video_id(row_id: str) -> str:
    if "_" not in row_id:
        return row_id
    head, tail = row_id.rsplit("_", 1)
    return head if tail.isdigit() else row_id


def load_rows(
    csv_path: Path,
) -> tuple[list[tuple[str, int]], Counter[int], defaultdict[str, set[int]]]:
    rows: list[tuple[str, int]] = []
    global_counts: Counter[int] = Counter()
    speakers_by_base: defaultdict[str, set[int]] = defaultdict(set)

    with open(csv_path, newline="", encoding="utf-8") as f:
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
            rows.append((b, sid))
            global_counts[sid] += 1
            speakers_by_base[b].add(sid)

    return rows, global_counts, speakers_by_base


def passes(
    base: str,
    speakers: set[int],
    global_counts: Counter[int],
    max_samples: int,
    ignore_speaker: int,
) -> bool:
    for s in speakers:
        if s == ignore_speaker:
            continue
        if global_counts[s] > max_samples:
            return False
    return True


def resolve_audio_path(csv_path: Path, audio_path: str) -> Path:
    raw = (audio_path or "").strip()
    if not raw:
        return Path()
    p = Path(raw)
    if p.is_absolute():
        return p
    return (csv_path.parent / p).resolve()


def ffprobe_duration_seconds(path: Path) -> float | None:
    if not path or not path.is_file():
        return None
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(path),
            ],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return float(out.strip())
    except (subprocess.CalledProcessError, ValueError, OSError):
        return None


def format_duration_hms(seconds: float) -> str:
    h = int(seconds // 3600)
    m = int((seconds % 3600) // 60)
    s = seconds % 60
    return f"{h}h {m}m {s:.1f}s ({seconds:.2f}s)"


def collect_manifest_paths_for_segment_ids(
    manifest_dirs: list[Path],
    segment_ids: set[str],
) -> dict[str, Path]:
    """Với mỗi ID segment cần có, lấy Audio_path đầu tiên gặp trong các manifest."""
    id_to_path: dict[str, Path] = {}
    for d in manifest_dirs:
        if not d.is_dir():
            continue
        for csv_file in sorted(d.glob("*.csv")):
            with open(csv_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if "ID" not in (reader.fieldnames or []) or "Audio_path" not in (
                    reader.fieldnames or []
                ):
                    continue
                for row in reader:
                    rid = (row.get("ID") or "").strip()
                    if not rid or rid not in segment_ids or rid in id_to_path:
                        continue
                    id_to_path[rid] = resolve_audio_path(
                        csv_file, row.get("Audio_path") or ""
                    )
            if len(id_to_path) >= len(segment_ids):
                break
        if len(id_to_path) >= len(segment_ids):
            break
    return id_to_path


def build_base_video_audio_seconds(
    cluster_csv: Path,
    manifest_dirs: list[Path],
    *,
    only_base_videos: set[str] | None = None,
) -> tuple[dict[str, float], dict[str, int]]:
    """
    Cộng thời lượng (giây) theo video gốc: mỗi dòng speaker_clusters = 1 segment,
    tra Audio_path trong manifest rồi ffprobe (cache theo file).

    Nếu only_base_videos không None, chỉ đọc segment thuộc các video gốc đó
    (ít ffprobe hơn nhiều khi chỉ cần tập Test).
    """
    segment_rows: list[tuple[str, str]] = []
    segment_ids: set[str] = set()
    with open(cluster_csv, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            rid = (row.get("ID") or "").strip()
            if not rid:
                continue
            b = base_video_id(rid)
            if only_base_videos is not None and b not in only_base_videos:
                continue
            segment_rows.append((rid, b))
            segment_ids.add(rid)

    id_to_path = collect_manifest_paths_for_segment_ids(manifest_dirs, segment_ids)
    path_dur: dict[Path, float] = {}
    n_missing_ffprobe = 0

    for p in set(id_to_path.values()):
        if not p or not p.name:
            continue
        d = ffprobe_duration_seconds(p)
        if d is None:
            n_missing_ffprobe += 1
            path_dur[p] = 0.0
        else:
            path_dur[p] = d

    base_sec: dict[str, float] = defaultdict(float)
    n_with_dur = 0
    n_missing_path = 0
    for rid, b in segment_rows:
        p = id_to_path.get(rid)
        if not p or not p.name:
            n_missing_path += 1
            continue
        d = path_dur.get(p, 0.0)
        if d > 0:
            n_with_dur += 1
        base_sec[b] += d

    meta = {
        "n_cluster_rows": len(segment_rows),
        "n_with_positive_duration": n_with_dur,
        "n_missing_manifest_path": n_missing_path,
        "n_paths_ffprobe_failed": n_missing_ffprobe,
    }
    return dict(base_sec), meta


def collect_manifest_rows_for_bases(
    csv_dirs: list[Path],
    ok_bases: set[str],
) -> tuple[dict[str, Path], int]:
    """
    Đọc mọi *.csv trong các thư mục; giữ các dòng có base_video_id(ID) thuộc ok_bases.
    Trả về (id -> đường dẫn audio đã resolve, đầu tiên thắng), và số lần ID trùng bị bỏ qua.
    """
    id_to_path: dict[str, Path] = {}
    duplicate_ids = 0

    for d in csv_dirs:
        if not d.is_dir():
            continue
        for csv_file in sorted(d.glob("*.csv")):
            with open(csv_file, newline="", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if "ID" not in (reader.fieldnames or []) or "Audio_path" not in (
                    reader.fieldnames or []
                ):
                    continue
                for row in reader:
                    rid = (row.get("ID") or "").strip()
                    if not rid:
                        continue
                    b = base_video_id(rid)
                    if b not in ok_bases:
                        continue
                    ap = resolve_audio_path(csv_file, row.get("Audio_path") or "")
                    if rid in id_to_path:
                        duplicate_ids += 1
                        continue
                    id_to_path[rid] = ap

    return id_to_path, duplicate_ids


def print_manifest_stats(
    csv_dirs: list[Path],
    ok_bases: set[str],
) -> None:
    id_to_path, dup = collect_manifest_rows_for_bases(csv_dirs, ok_bases)
    n_samples = len(id_to_path)

    dur_by_file: dict[Path, float] = {}
    missing_files: list[str] = []
    total_sec = 0.0

    for rid, apath in id_to_path.items():
        if not apath or not apath.name:
            missing_files.append(f"{rid} (Audio_path trống)")
            continue
        if apath in dur_by_file:
            total_sec += dur_by_file[apath]
            continue
        d = ffprobe_duration_seconds(apath)
        if d is None:
            missing_files.append(f"{rid} -> {apath}")
            dur_by_file[apath] = 0.0
            continue
        dur_by_file[apath] = d
        total_sec += d

    h = int(total_sec // 3600)
    m = int((total_sec % 3600) // 60)
    s = total_sec % 60

    print("\n=== Thống kê manifest (video gốc đạt điều kiện cụm) ===")
    print(f"Thư mục quét: {', '.join(str(p) for p in csv_dirs)}")
    print(f"Số mẫu (ID duy nhất trong các CSV): {n_samples}")
    if dup:
        print(f"Dòng trùng ID đã bỏ (giữ bản ghi đầu): {dup}")
    print(f"Tổng thời lượng audio (ffprobe): {total_sec:.2f} s (~{h}h {m}m {s:.1f}s)")
    if missing_files:
        print(f"Cảnh báo: không lấy được thời lượng / thiếu file: {len(missing_files)} mục")
        for line in missing_files[:15]:
            print(f"  - {line}")
        if len(missing_files) > 15:
            print(f"  ... và {len(missing_files) - 15} mục nữa")


def main() -> None:
    ap = argparse.ArgumentParser(
        description="Liệt kê video gốc không chứa cụm speaker quá phổ biến (> N mẫu)."
    )
    ap.add_argument(
        "csv_path",
        type=Path,
        nargs="?",
        default=Path(__file__).resolve().parent / "speaker_clusters.csv",
        help="File speaker_clusters.csv",
    )
    ap.add_argument(
        "--max-samples",
        type=int,
        default=1500,
        help="Ngưỡng tối đa số mẫu toàn dataset cho mỗi speaker_id (mặc định 1500)",
    )
    ap.add_argument(
        "--ignore-speaker",
        type=int,
        default=-1,
        help="Bỏ qua speaker_id này khi kiểm tra (mặc định -1 = nhiễu)",
    )
    ap.add_argument(
        "--out-txt",
        type=Path,
        default=None,
        help="Ghi danh sách video gốc đạt, một dòng một tên",
    )
    ap.add_argument(
        "--out-csv",
        type=Path,
        default=None,
        help="Ghi CSV: base_video, n_subvideos, speaker_ids, max_global_count (trong các cụm được xét)",
    )
    ap.add_argument(
        "--stats-from-csv-dirs",
        type=Path,
        nargs="*",
        default=None,
        metavar="DIR",
        help=(
            "Một hoặc nhiều thư mục chứa manifest CSV (cột ID, Audio_path). "
            "In thống kê: số mẫu (ID duy nhất) và tổng thời lượng file audio (ffprobe) "
            "chỉ cho các video gốc đạt điều kiện."
        ),
    )
    args = ap.parse_args()

    _rows, global_counts, speakers_by_base = load_rows(args.csv_path)
    bases = sorted(speakers_by_base.keys())

    ok_bases = [
        b
        for b in bases
        if passes(b, speakers_by_base[b], global_counts, args.max_samples, args.ignore_speaker)
    ]

    n_sub = Counter(b for b, _ in _rows)

    print(f"File: {args.csv_path}")
    print(f"Ngưỡng: mỗi speaker_id (trừ {args.ignore_speaker}) có tổng mẫu <= {args.max_samples}")
    print(f"Tổng video gốc: {len(bases)}")
    print(f"Video đạt: {len(ok_bases)}")

    if args.out_txt:
        args.out_txt.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_txt, "w", encoding="utf-8") as f:
            for b in ok_bases:
                f.write(b + "\n")
        print(f"Đã ghi: {args.out_txt}")

    if args.out_csv:
        args.out_csv.parent.mkdir(parents=True, exist_ok=True)
        with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(
                ["base_video", "n_subvideos", "speaker_ids", "max_global_count_nonignored"]
            )
            for b in ok_bases:
                sp = speakers_by_base[b]
                non_ig = [s for s in sp if s != args.ignore_speaker]
                max_g = max((global_counts[s] for s in non_ig), default=0)
                w.writerow(
                    [
                        b,
                        n_sub[b],
                        " ".join(str(s) for s in sorted(sp)),
                        max_g,
                    ]
                )
        print(f"Đã ghi: {args.out_csv}")

    if args.stats_from_csv_dirs:
        ok_set = set(ok_bases)
        print_manifest_stats(list(args.stats_from_csv_dirs), ok_set)


if __name__ == "__main__":
    main()
