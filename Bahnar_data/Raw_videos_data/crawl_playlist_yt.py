#!/usr/bin/env python3
"""
Download videos from multiple YouTube playlists with yt_dlp.

Key features for large-scale crawling:
- Handles thousands of videos safely.
- Persists downloaded video IDs so reruns can resume.
- Skips duplicate videos across playlists.
- Retries failed downloads to reduce transient network issues.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, Iterable, List, Set

import yt_dlp

PLAYLISTS = [
    {
        "name": "bahnar_old_1",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QRwgdejpwlAbKyVwhR-eBdD",
    },
    {
        "name": "bahnar_old_2",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QQ9zmmDH5bGpsKgDjHL_KEk",
    },
    {
        "name": "bahnar_2026",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QRt2Ls1z1FnzjIf_WzbvHNx",
    },
    {
        "name": "bana_2026",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QRefaI_bEHHy_aRukP4wgwf",
    },
    {
        "name": "bahnar_2025",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QQ9zmmDH5bGpsKgDjHL_KEk",
    },
    {
        "name": "bahnar_2024",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QQbrRoitlZUvJqmyhkLBo7W",
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download YouTube playlist videos with dedupe.")
    parser.add_argument(
        "--output-dir",
        default="./downloads",
        help="Directory to store downloaded videos (default: ./downloads).",
    )
    parser.add_argument(
        "--state-dir",
        default="./state",
        help="Directory to store crawl state files (default: ./state).",
    )
    parser.add_argument(
        "--video-format",
        default="bv*+ba/b",
        help="yt_dlp format selector (default: bv*+ba/b).",
    )
    parser.add_argument(
        "--max-retries",
        type=int,
        default=3,
        help="Retry count per video when download fails (default: 3).",
    )
    parser.add_argument(
        "--sleep-between",
        type=float,
        default=1.0,
        help="Sleep seconds between each video request (default: 1.0).",
    )
    parser.add_argument(
        "--playlist-items",
        default=None,
        help=(
            "Optional yt_dlp playlist_items filter, e.g. '1-500' for chunking large runs. "
            "Default: download all items in each playlist."
        ),
    )
    return parser.parse_args()


def ensure_dir(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def load_id_set(path: Path) -> Set[str]:
    if not path.exists():
        return set()
    ids: Set[str] = set()
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            video_id = line.strip()
            if video_id:
                ids.add(video_id)
    return ids


def append_id(path: Path, video_id: str) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(f"{video_id}\n")
        f.flush()


def append_fail_log(path: Path, payload: Dict) -> None:
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        f.flush()


def extract_playlist_video_ids(playlist_url: str, playlist_items: str | None = None) -> List[str]:
    opts = {
        "quiet": True,
        "extract_flat": True,
        "skip_download": True,
        "ignoreerrors": True,
    }
    if playlist_items:
        opts["playlist_items"] = playlist_items

    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(playlist_url, download=False)

    entries = info.get("entries", []) if isinstance(info, dict) else []
    video_ids: List[str] = []
    for item in entries:
        if not item:
            continue
        vid = item.get("id")
        if vid:
            video_ids.append(vid)
    return video_ids


def download_video(
    video_id: str,
    playlist_name: str,
    output_dir: Path,
    video_format: str,
    max_retries: int,
) -> bool:
    video_url = f"https://www.youtube.com/watch?v={video_id}"
    outtmpl = str(output_dir / playlist_name / "%(upload_date)s_%(title).180B_%(id)s.%(ext)s")

    opts = {
        "format": video_format,
        "outtmpl": outtmpl,
        "noplaylist": True,
        "quiet": False,
        "continuedl": True,
        "retries": 10,
        "fragment_retries": 10,
        "concurrent_fragment_downloads": 4,
        "ignoreerrors": False,
        "writethumbnail": False,
        "writesubtitles": False,
    }

    for attempt in range(1, max_retries + 1):
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([video_url])
            return True
        except Exception as exc:  # noqa: BLE001
            print(
                f"[WARN] Failed video_id={video_id}, playlist={playlist_name}, "
                f"attempt={attempt}/{max_retries}, error={exc}"
            )
            if attempt < max_retries:
                time.sleep(min(6, attempt * 2))
    return False


def crawl_playlists(args: argparse.Namespace) -> None:
    output_dir = ensure_dir(Path(args.output_dir).resolve())
    state_dir = ensure_dir(Path(args.state_dir).resolve())
    done_ids_file = state_dir / "downloaded_video_ids.txt"
    failed_file = state_dir / "failed_videos.jsonl"

    downloaded_ids = load_id_set(done_ids_file)
    print(f"[INFO] Loaded {len(downloaded_ids)} downloaded video IDs from state.")

    total_candidates = 0
    total_skipped = 0
    total_downloaded = 0
    total_failed = 0

    for p in PLAYLISTS:
        playlist_name = p["name"]
        playlist_url = p["url"]
        print(f"\n[INFO] Scanning playlist: {playlist_name}")

        try:
            video_ids = extract_playlist_video_ids(playlist_url, playlist_items=args.playlist_items)
        except Exception as exc:  # noqa: BLE001
            print(f"[ERROR] Could not scan playlist={playlist_name}, error={exc}")
            continue

        print(f"[INFO] Found {len(video_ids)} entries in {playlist_name}.")

        for idx, video_id in enumerate(video_ids, start=1):
            total_candidates += 1
            if video_id in downloaded_ids:
                total_skipped += 1
                print(f"[SKIP] {playlist_name} [{idx}/{len(video_ids)}] {video_id} (already downloaded)")
                continue

            print(f"[DOWN] {playlist_name} [{idx}/{len(video_ids)}] {video_id}")
            ok = download_video(
                video_id=video_id,
                playlist_name=playlist_name,
                output_dir=output_dir,
                video_format=args.video_format,
                max_retries=args.max_retries,
            )

            if ok:
                downloaded_ids.add(video_id)
                append_id(done_ids_file, video_id)
                total_downloaded += 1
            else:
                total_failed += 1
                append_fail_log(
                    failed_file,
                    {
                        "video_id": video_id,
                        "playlist_name": playlist_name,
                        "playlist_url": playlist_url,
                        "ts": int(time.time()),
                    },
                )

            if args.sleep_between > 0:
                time.sleep(args.sleep_between)

    print("\n========== DONE ==========")
    print(f"Total playlist entries seen : {total_candidates}")
    print(f"Skipped (already downloaded): {total_skipped}")
    print(f"Downloaded (new)            : {total_downloaded}")
    print(f"Failed                      : {total_failed}")
    print(f"Downloaded IDs file         : {done_ids_file}")
    print(f"Failed log file             : {failed_file}")
    print("==========================")


def main() -> None:
    args = parse_args()
    crawl_playlists(args)


if __name__ == "__main__":
    main()
