import os
import re
import json
import time
import queue
import io
import argparse
import traceback
from pathlib import Path
from threading import Thread, Lock
from contextlib import redirect_stdout, redirect_stderr

from yt_dlp import YoutubeDL

# Reuse processing primitives from existing script (no behavior changes there).
from process_bahnar import (
    safe_print,
    extract_audio,
    run_videosubfinder,
    cleanup_vsf_folders,
    get_disk_usage_gb,
    _is_valid_video,
    AUDIO_FORMAT,
)


PLAYLISTS = [
    {
        "name": "bahnar_old_1",
        "url": "https://www.youtube.com/playlist?list=PLM1poDh0i5QRwgdejpwlAbKyVwhR-eBdD",
    },
]

OUTPUT_DIR_DEFAULT = "/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/bahnar_processed_yt_vtv5_playlist_2000"
UI_LOCK = Lock()


def _trim_label(text: str, max_len: int = 56) -> str:
    if len(text) <= max_len:
        return text
    return text[: max_len - 3] + "..."


def render_progress_line(stats: dict, current: str = "", phase: str = "idle") -> None:
    total = stats.get("total", 0)
    listed = stats.get("listed", 0)
    downloaded = stats.get("downloaded", 0)
    processed = stats.get("processed", 0)
    failed = stats.get("failed", 0)
    active = _trim_label(current) if current else "-"
    line = (
        f"\r[{phase:<9}] listed {listed}/{total} | "
        f"downloaded {downloaded} | processed {processed} | failed {failed} | {active:<56}"
    )
    with UI_LOCK:
        print(line, end="", flush=True)


def render_progress_final() -> None:
    with UI_LOCK:
        print("", flush=True)


def _slugify(name: str, max_len: int = 120) -> str:
    name = name.strip()
    name = re.sub(r"[^\w\-\.]+", "_", name, flags=re.UNICODE)
    name = re.sub(r"_+", "_", name)
    name = name.strip("_.-")
    return (name[:max_len] or "video")


def _progress_path(output_dir: str) -> str:
    return os.path.join(output_dir, "playlist_pipeline_progress.json")


def load_progress(output_dir: str) -> dict:
    p = _progress_path(output_dir)
    if not os.path.exists(p):
        return {"videos": {}, "updated_at": time.time()}
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"videos": {}, "updated_at": time.time()}
        data.setdefault("videos", {})
        return data
    except Exception:
        return {"videos": {}, "updated_at": time.time()}


def save_progress(output_dir: str, progress: dict) -> None:
    progress["updated_at"] = time.time()
    p = _progress_path(output_dir)
    tmp = p + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, ensure_ascii=False)
    os.replace(tmp, p)


def list_playlist_entries(ydl: YoutubeDL, playlist_url: str):
    info = ydl.extract_info(playlist_url, download=False)
    entries = info.get("entries") or []
    for e in entries:
        if not e:
            continue
        # yt_dlp may return flat entries depending on extractor; normalize to URL-ish.
        url = e.get("url") or e.get("webpage_url") or e.get("id")
        yield {
            "id": e.get("id"),
            "title": e.get("title"),
            "url": url,
        }


def resolve_video_info(ydl: YoutubeDL, entry_url: str) -> dict:
    # If entry_url is an id, prefixing isn't always safe; yt_dlp handles bare IDs for YT.
    return ydl.extract_info(entry_url, download=False)


def download_video_to_path(
    ydl_opts_base: dict,
    webpage_url: str,
    out_path: str,
    max_height: int | None = None,
    label: str | None = None,
) -> bool:
    if os.path.exists(out_path) and _is_valid_video(out_path):
        return True
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    # We create a fresh YDL per download to avoid cross-talk.
    opts = dict(ydl_opts_base)
    opts["outtmpl"] = {"default": out_path}
    if max_height is not None:
        opts["format"] = (
            f"bestvideo[height<={max_height}]+bestaudio/"
            f"best[height<={max_height}]/"
            "bestvideo+bestaudio/best"
        )

    with YoutubeDL(opts) as ydl:
        try:
            ydl.download([webpage_url])
        except Exception:
            return False

    return os.path.exists(out_path) and _is_valid_video(out_path)


def process_video_file(video_path: str, output_base_dir: str, video_key: str, keep_video: bool) -> bool:
    folder_name = _slugify(video_key)
    video_folder = os.path.join(output_base_dir, folder_name)
    os.makedirs(video_folder, exist_ok=True)

    audio_path = os.path.join(video_folder, f"{folder_name}.{AUDIO_FORMAT}")
    vsf_output_dir = os.path.join(video_folder, "subtitle_images")
    os.makedirs(vsf_output_dir, exist_ok=True)

    # Keep console compact: suppress verbose internals of processing helpers.
    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        ok_audio = extract_audio(video_path, audio_path, video_key)
        run_videosubfinder(video_path, vsf_output_dir, video_key)
        cleanup_vsf_folders(vsf_output_dir, video_key)

    if not keep_video:
        try:
            os.remove(video_path)
        except Exception:
            pass

    return bool(ok_audio)


def downloader_thread(
    q: queue.Queue,
    playlist_url: str,
    output_dir: str,
    staging_dir: str,
    progress: dict,
    progress_lock: Lock,
    ydl_list_opts: dict,
    ydl_download_opts: dict,
    max_videos: int | None,
    start_index: int,
    max_height: int | None,
    stats: dict,
):
    try:
        with YoutubeDL(ydl_list_opts) as ydl:
            entries = list(list_playlist_entries(ydl, playlist_url))

        total = len(entries)
        with progress_lock:
            stats["total"] = total
            stats["listed"] = 0
        render_progress_line(stats, phase="listing")

        end_index = total if max_videos is None else min(total, start_index + max_videos)
        subset = entries[start_index:end_index]
        with progress_lock:
            stats["total"] = len(subset)
            stats["listed"] = 0

        for i, e in enumerate(subset, start=start_index):
            entry_url = e["url"]
            if not entry_url:
                continue

            # Resolve full info to get stable id/title/url.
            with YoutubeDL(ydl_list_opts) as ydl:
                info = resolve_video_info(ydl, entry_url)

            video_id = info.get("id") or e.get("id") or str(i)
            title = info.get("title") or e.get("title") or video_id
            webpage_url = info.get("webpage_url") or entry_url
            video_key = f"{video_id}__{title}"

            with progress_lock:
                st = progress["videos"].get(video_id, {})
                if st.get("processed"):
                    stats["listed"] += 1
                    stats["processed"] += 1
                    render_progress_line(stats, current=video_key, phase="skip")
                    continue

            out_name = _slugify(video_key) + ".mkv"
            out_path = os.path.join(staging_dir, out_name)

            with progress_lock:
                st = progress["videos"].setdefault(video_id, {})
                st.setdefault("title", title)
                st.setdefault("webpage_url", webpage_url)
                st["staging_path"] = out_path
                save_progress(output_dir, progress)
                stats["listed"] += 1
                render_progress_line(stats, current=video_key, phase="download")

            ok = download_video_to_path(
                ydl_opts_base=ydl_download_opts,
                webpage_url=webpage_url,
                out_path=out_path,
                max_height=max_height,
                label=video_key,
            )
            if not ok:
                with progress_lock:
                    st = progress["videos"].setdefault(video_id, {})
                    st["download_failed"] = True
                    st["last_error"] = "download_failed"
                    stats["failed"] += 1
                    save_progress(output_dir, progress)
                    render_progress_line(stats, current=video_key, phase="dl_fail")
                continue

            with progress_lock:
                st = progress["videos"].setdefault(video_id, {})
                st["downloaded"] = True
                st["download_failed"] = False
                stats["downloaded"] += 1
                save_progress(output_dir, progress)
                render_progress_line(stats, current=video_key, phase="queued")

            q.put(
                {
                    "video_id": video_id,
                    "video_key": video_key,
                    "video_path": out_path,
                }
            )
    except Exception as e:
        with progress_lock:
            stats["failed"] += 1
            render_progress_line(stats, current=f"downloader_error: {e}", phase="fatal")
    finally:
        q.put(None)  # sentinel


def processor_thread(
    q: queue.Queue,
    output_dir: str,
    progress: dict,
    progress_lock: Lock,
    stats: dict,
):
    while True:
        job = q.get()
        if job is None:
            q.task_done()
            break

        video_id = job["video_id"]
        video_key = job["video_key"]
        video_path = job["video_path"]

        try:
            if not os.path.exists(video_path) or not _is_valid_video(video_path):
                with progress_lock:
                    st = progress["videos"].setdefault(video_id, {})
                    st["last_error"] = "invalid_downloaded_file"
                    stats["failed"] += 1
                    save_progress(output_dir, progress)
                    render_progress_line(stats, current=video_key, phase="invalid")
                q.task_done()
                continue

            with progress_lock:
                render_progress_line(stats, current=video_key, phase="process")
            ok = process_video_file(video_path, output_dir, video_key, keep_video=False)
            with progress_lock:
                st = progress["videos"].setdefault(video_id, {})
                st["processed"] = bool(ok)
                st["processed_at"] = time.time()
                st["last_error"] = None if ok else "process_failed"
                if ok:
                    stats["processed"] += 1
                else:
                    stats["failed"] += 1
                save_progress(output_dir, progress)
                render_progress_line(stats, current=video_key, phase="done" if ok else "proc_fail")
        except Exception as e:
            with progress_lock:
                st = progress["videos"].setdefault(video_id, {})
                st["processed"] = False
                st["last_error"] = f"exception:{type(e).__name__}"
                stats["failed"] += 1
                save_progress(output_dir, progress)
                render_progress_line(stats, current=f"{video_key} ({type(e).__name__})", phase="except")
        finally:
            q.task_done()


def main():
    parser = argparse.ArgumentParser(description="Download a YouTube playlist (HLS/m3u8 preferred) and process videos concurrently.")
    parser.add_argument("--playlist-name", type=str, default=PLAYLISTS[0]["name"], help="Name in PLAYLISTS")
    parser.add_argument(
        "--output-dir",
        type=str,
        default=OUTPUT_DIR_DEFAULT,
        help=f"Output base dir (processed results + progress JSON). Default: {OUTPUT_DIR_DEFAULT}",
    )
    parser.add_argument("--queue-size", type=int, default=5, help="Max queued downloaded videos waiting for processing")
    parser.add_argument("--max-videos", type=int, default=None, help="Process at most N videos from start-index")
    parser.add_argument("--start-index", type=int, default=0, help="Start index in playlist (0-based)")
    parser.add_argument("--cookies", type=str, default=None, help="Optional cookies.txt for yt_dlp")
    parser.add_argument("--max-height", type=int, default=720, help="Max video height (e.g. 720 to cap 720p). Use 0 to disable.")

    args = parser.parse_args()

    pl = next((p for p in PLAYLISTS if p["name"] == args.playlist_name), None)
    if not pl:
        raise SystemExit(f"Unknown playlist-name: {args.playlist_name}. Options: {[p['name'] for p in PLAYLISTS]}")

    output_dir = os.path.abspath(args.output_dir)
    os.makedirs(output_dir, exist_ok=True)
    staging_dir = os.path.join(output_dir, "_staging_videos")
    os.makedirs(staging_dir, exist_ok=True)

    progress = load_progress(output_dir)
    progress_lock = Lock()
    stats = {"total": 0, "listed": 0, "downloaded": 0, "processed": 0, "failed": 0}

    # yt_dlp options: keep logs readable; prefer ffmpeg for HLS.
    common = {
        "quiet": True,
        "no_warnings": True,
        "noprogress": False,
        "retries": 3,
        "fragment_retries": 3,
        "consoletitle": False,
    }
    if args.cookies:
        common["cookiefile"] = args.cookies

    ydl_list_opts = {
        **common,
        "skip_download": True,
        "extract_flat": True,  # faster listing for large playlists
    }
    ydl_download_opts = {
        **common,
        "skip_download": False,
        "format": "bestvideo+bestaudio/best",
        "merge_output_format": "mkv",
    }

    max_height = None if (args.max_height is None or args.max_height <= 0) else int(args.max_height)

    q: queue.Queue = queue.Queue(maxsize=max(args.queue_size, 1))

    t_down = Thread(
        target=downloader_thread,
        daemon=True,
        args=(
            q,
            pl["url"],
            output_dir,
            staging_dir,
            progress,
            progress_lock,
            ydl_list_opts,
            ydl_download_opts,
            args.max_videos,
            args.start_index,
            max_height,
            stats,
        ),
    )
    t_proc = Thread(
        target=processor_thread,
        daemon=True,
        args=(q, output_dir, progress, progress_lock, stats),
    )

    safe_print("Start pipeline: compact progress mode")

    t_proc.start()
    t_down.start()

    t_down.join()
    q.join()
    t_proc.join()

    render_progress_final()
    safe_print(
        f"Done. total={stats['total']} downloaded={stats['downloaded']} processed={stats['processed']} failed={stats['failed']}"
    )


if __name__ == "__main__":
    main()

