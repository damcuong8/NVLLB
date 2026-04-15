#!/usr/bin/env python3
"""
VAD + ASR Pipeline for Bahnar Audio Files
==========================================
Script xử lý file audio (m4a, wav, flac, mp3, ogg, ...) từ thư mục đầu vào:
1. Chạy VAD (Voice Activity Detection) với Silero VAD
2. Chia segments theo silence
3. Chạy ASR (Automatic Speech Recognition) với omnilingual_asr
4. Xuất ra file CSV với transcript (`{stem_audio}.csv` trong output_dir; không hậu tố `_vad_asr` — phân biệt giai đoạn bằng thư mục).

Tiến trình (resume/retry):
- Trong output_dir có file vad_asr_progress.json lưu danh sách completed và failed.
- Lần chạy sau: chỉ bỏ qua file nằm trong completed (đã xử lý xong trong lần chạy trước); file từng gặp lỗi → tự động chạy lại.

Usage:
    python vad_asr_pipeline.py --input_dir ./kaggle_output --output_dir ./vad_asr_output
    python vad_asr_pipeline.py  # Sử dụng default: input=kaggle_output, output=vad_asr_output
"""

import os
import sys
import json
import tempfile
import argparse
import statistics
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict, Tuple, Set

# Logger; được cấu hình ghi file trong main() sau khi có output_dir
logger = logging.getLogger("vad_asr_pipeline")

import torch
import torchaudio
import numpy as np
import pandas as pd
from tqdm.auto import tqdm

# =========================
# Config mặc định
# =========================
DEFAULT_INPUT_DIR = "/home/uet/cuongdam/S2T/Bahnar_data/Raw_videos_data/bahnar_processed_yt_vtv5_14_03_2026"
DEFAULT_OUTPUT_DIR = "/home/uet/cuongdam/S2T/Bahnar_data/VAD_ASR_results/Master/vad_asr_output_yt_vtv5_14_03_2026"
DEFAULT_MODEL_CACHE_DIR = str(Path(__file__).resolve().parent / "model_cache")
MODEL_CARD = "omniASR_LLM_7B_v2"

# VAD Config
TARGET_SR = 16000
DEFAULT_THRESHOLD = 0.56
DEFAULT_MIN_SPEECH_MS = 0.0
DEFAULT_MIN_SILENCE_MS = 0.0
DEFAULT_SPEECH_PAD_MS = 0.0
TRIM_OFFSET_S = 0

# Split Config
MAX_DURATION = 38.0  # seconds
MIN_DURATION = 2.0   # seconds
MAX_SILENCE = 2.0    # seconds — chia tiếp nếu silence giữa các speech segments > ngưỡng này
# Pad mỗi bên trước khi cắt segment (VAD có thể cắt sát)
DEFAULT_SEGMENT_PAD_S = 0.032  # seconds, mỗi bên (đầu/cuối)

# ASR Config
BATCH_SIZE = 16
LANG = "bdq_Latn"  # Ngôn ngữ Bahnar


def setup_logging(output_dir: str) -> str:
    """
    Cấu hình logger: ghi vừa ra file log trong output_dir, vừa ra console.
    Trả về đường dẫn file log.
    """
    logger.setLevel(logging.DEBUG)
    logger.handlers.clear()

    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    log_filename = f"vad_asr_pipeline_{timestamp}.log"
    log_path = os.path.join(output_dir, log_filename)

    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s", datefmt="%Y-%m-%d %H:%M:%S"))

    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    logger.info("Log file: %s", log_path)
    return log_path


def load_silero_vad(device, cache_dir: str = None):
    """Load Silero VAD model"""
    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        torch.hub.set_dir(cache_dir)
        logger.info("Silero VAD hub cache: %s", cache_dir)
    logger.info("Loading Silero VAD model...")
    model, utils = torch.hub.load('snakers4/silero-vad', 'silero_vad', force_reload=False)
    (get_speech_timestamps, save_audio, read_audio, VADIterator, collect_chunks) = utils
    model.to(device)
    model.eval()
    logger.info("Loaded silero_vad model on %s", device)
    return model, utils


def run_vad_on_waveform_samples(wav_cpu: torch.Tensor, sr: int, model, utils, device,
                                threshold=DEFAULT_THRESHOLD,
                                min_speech_ms=DEFAULT_MIN_SPEECH_MS,
                                min_silence_ms=DEFAULT_MIN_SILENCE_MS,
                                speech_pad_ms=DEFAULT_SPEECH_PAD_MS):
    """
    Run get_speech_timestamps with return_seconds=False so we get exact sample indices.
    Returns: list of dicts {'start': start_sample, 'end': end_sample}
    """
    get_speech_timestamps = utils[0]
    
    if isinstance(wav_cpu, np.ndarray):
        wav_cpu = torch.from_numpy(wav_cpu)
    if wav_cpu.dim() > 1:
        wav_cpu = wav_cpu.squeeze(0)

    wav_dev = wav_cpu.to(device)
    ts_samples = get_speech_timestamps(
        wav_dev,
        model,
        sampling_rate=sr,
        threshold=threshold,
        min_speech_duration_ms=min_speech_ms,
        min_silence_duration_ms=min_silence_ms,
        speech_pad_ms=speech_pad_ms,
        return_seconds=False
    )
    
    cleaned = []
    for seg in ts_samples:
        s = int(seg['start'])
        e = int(seg['end'])
        cleaned.append({'start': s, 'end': e})
    return cleaned


def split_by_silences_in_samples(
    speech_segments: List[Dict[str, int]],
    video_duration: float,
    sample_rate: int,
    max_duration: float = MAX_DURATION,
    min_duration: float = MIN_DURATION,
    max_silence: float = MAX_SILENCE,
) -> Tuple[List[Tuple[int, int]], List[Dict]]:
    """
    Chia video thành các phần bằng chiến lược chia để trị,
    với tất cả các tính toán nội bộ được thực hiện bằng đơn vị sample.

    Ngoài điều kiện max_duration, nếu region nằm trong ngưỡng
    [min_duration, max_duration] nhưng chứa silence > max_silence
    thì vẫn tiếp tục chia.
    """
    if not speech_segments:
        return [], []

    max_duration_samples = int(max_duration * sample_rate)
    min_duration_samples = int(min_duration * sample_rate)
    max_silence_samples = int(max_silence * sample_rate)
    
    speech_segments_samples = [
        (int(segment["start"]), int(segment["end"]))
        for segment in speech_segments
    ]

    silence_stats: List[Dict] = []

    def _collect_silences(start_idx: int, end_idx: int) -> List[Dict]:
        """Thu thập tất cả silence gaps giữa các speech segments trong [start_idx, end_idx]."""
        sils = []
        for i in range(start_idx, end_idx):
            silence_start_sample = speech_segments_samples[i][1]
            silence_end_sample = speech_segments_samples[i+1][0]
            duration_in_samples = silence_end_sample - silence_start_sample
            if duration_in_samples > 0:
                sils.append({
                    "duration": duration_in_samples,
                    "split_idx": i,
                    "midpoint": (silence_start_sample + silence_end_sample) / 2.0
                })
        return sils

    def _needs_split(start_idx: int, end_idx: int, silences: List[Dict]) -> bool:
        """Kiểm tra xem region có cần chia tiếp không (vượt max_duration HOẶC có silence > max_silence)."""
        current_start_sample = speech_segments_samples[start_idx][0]
        current_end_sample = speech_segments_samples[end_idx][1]
        if current_end_sample - current_start_sample > max_duration_samples:
            return True
        for s in silences:
            if s["duration"] > max_silence_samples:
                return True
        return False

    def _record_region_stats(start_idx: int, end_idx: int) -> None:
        """Ghi silence stats cho một region leaf (không chia thêm)."""
        current_start_sample = speech_segments_samples[start_idx][0]
        current_end_sample = speech_segments_samples[end_idx][1]
        current_duration_samples = current_end_sample - current_start_sample

        silences_in_region = []
        for i in range(start_idx, end_idx):
            silence_start_seconds = speech_segments_samples[i][1] / sample_rate
            silence_end_seconds = speech_segments_samples[i+1][0] / sample_rate
            duration_in_seconds = silence_end_seconds - silence_start_seconds
            sil = {
                "start_seconds": silence_start_seconds,
                "end_seconds": silence_end_seconds,
                "duration_seconds": duration_in_seconds,
            }
            silences_in_region.append(sil)

        durations_seconds = [s["duration_seconds"] for s in silences_in_region]
        num_silences = len(durations_seconds)
        total_silence_seconds = sum(durations_seconds) if num_silences > 0 else 0.0
        max_sil_s = max(durations_seconds) if num_silences > 0 else None
        min_sil_s = min(durations_seconds) if num_silences > 0 else None
        mean_sil_s = statistics.mean(durations_seconds) if num_silences > 0 else None
        median_sil_s = statistics.median(durations_seconds) if num_silences > 0 else None

        silence_stats.append({
            "region_start_seconds": current_start_sample / sample_rate,
            "region_end_seconds": current_end_sample / sample_rate,
            "region_duration_seconds": current_duration_samples / sample_rate,
            "num_silences": num_silences,
            "total_silence_seconds": total_silence_seconds,
            "max_silence_seconds": max_sil_s,
            "min_silence_seconds": min_sil_s,
            "mean_silence_seconds": mean_sil_s,
            "median_silence_seconds": median_sil_s,
            "silences": silences_in_region,
        })

    def _recursive_split(start_idx: int, end_idx: int) -> List[Tuple[int, int]]:
        current_start_sample = speech_segments_samples[start_idx][0]
        current_end_sample = speech_segments_samples[end_idx][1]

        silences = _collect_silences(start_idx, end_idx)

        if not _needs_split(start_idx, end_idx, silences):
            _record_region_stats(start_idx, end_idx)
            return [(current_start_sample, current_end_sample)]

        if not silences:
            _record_region_stats(start_idx, end_idx)
            return [(current_start_sample, current_end_sample)]

        interval_midpoint = (current_start_sample + current_end_sample) / 2.0
        silences.sort(
            key=lambda s: (-s["duration"], abs(s["midpoint"] - interval_midpoint))
        )

        for silence in silences:
            split_idx = silence["split_idx"]
            
            left_duration_samples = speech_segments_samples[split_idx][1] - speech_segments_samples[start_idx][0]
            right_duration_samples = speech_segments_samples[end_idx][1] - speech_segments_samples[split_idx + 1][0]

            if left_duration_samples >= min_duration_samples and right_duration_samples >= min_duration_samples:
                left_parts = _recursive_split(start_idx, split_idx)
                right_parts = _recursive_split(split_idx + 1, end_idx)
                return left_parts + right_parts

        _record_region_stats(start_idx, end_idx)
        return [(current_start_sample, current_end_sample)]

    final_parts_samples = _recursive_split(0, len(speech_segments_samples) - 1)
    return final_parts_samples, silence_stats


def process_vad_for_file(
    filepath: str,
    model,
    utils,
    device,
    trim_offset_s: float = TRIM_OFFSET_S,
    max_duration: float = MAX_DURATION,
    min_duration: float = MIN_DURATION,
    max_silence: float = MAX_SILENCE,
):
    """
    Chạy VAD cho một file audio và trả về DataFrame với các segments.
    """
    read_audio = utils[2]
    trim_offset_samples = int(trim_offset_s * TARGET_SR)
    
    try:
        wav_cpu = read_audio(filepath, TARGET_SR)
    except Exception as e:
        logger.warning("Skipping %s (load error: %s)", filepath, e)
        return None

    if isinstance(wav_cpu, torch.Tensor):
        if wav_cpu.dim() > 1:
            wav_cpu = wav_cpu.squeeze(0).cpu()
        else:
            wav_cpu = wav_cpu.cpu()
    else:
        wav_cpu = torch.as_tensor(wav_cpu, dtype=torch.float32)

    sr = TARGET_SR
    n_samples_orig = wav_cpu.shape[-1]
    file_duration = float(n_samples_orig / sr)

    if n_samples_orig <= trim_offset_samples:
        logger.warning("Skipping %s (shorter than trim offset %s s).", filepath, trim_offset_s)
        return None

    wav_trim = wav_cpu[trim_offset_samples:]
    n_samples_trim = wav_trim.shape[-1]

    speech_timestamps_samples = run_vad_on_waveform_samples(
        wav_trim, sr, model, utils, device,
        threshold=DEFAULT_THRESHOLD,
        min_speech_ms=DEFAULT_MIN_SPEECH_MS,
        min_silence_ms=DEFAULT_MIN_SILENCE_MS,
        speech_pad_ms=DEFAULT_SPEECH_PAD_MS
    )

    if not speech_timestamps_samples:
        logger.warning("No speech detected in %s", filepath)
        return None

    final_parts_samples, silence_stats = split_by_silences_in_samples(
        speech_segments=speech_timestamps_samples,
        video_duration=(n_samples_trim / sr),
        sample_rate=sr,
        max_duration=max_duration,
        min_duration=min_duration,
        max_silence=max_silence,
    )

    if not final_parts_samples:
        return None

    starts_abs = [s + trim_offset_samples for s, _ in final_parts_samples]
    ends_abs = [e + trim_offset_samples for _, e in final_parts_samples]

    rows = []
    for i, (start_sample_rel, end_sample_rel) in enumerate(final_parts_samples):
        start_sample = start_sample_rel + trim_offset_samples
        end_sample = end_sample_rel + trim_offset_samples

        start_s = start_sample / sr
        end_s = end_sample / sr
        duration_s = end_s - start_s

        if i == len(final_parts_samples) - 1:
            silence_after = 0.0
        else:
            next_start_sample_abs = starts_abs[i+1]
            silence_after = (next_start_sample_abs - end_sample) / sr
            if silence_after < 0:
                silence_after = 0.0

        rows.append({
            "filename": os.path.basename(filepath),
            "segment_index": i,
            "start_sample": int(start_sample),
            "end_sample": int(end_sample),
            "start_s": float(start_s),
            "end_s": float(end_s),
            "duration_s": float(duration_s),
            "silence_after_s": float(silence_after),
            "file_duration_s": float(file_duration)
        })

    df = pd.DataFrame(rows, columns=[
        "filename", "segment_index", "start_sample", "end_sample", "start_s", "end_s",
        "duration_s", "silence_after_s", "file_duration_s"
    ])
    
    return df


def extract_audio_segment(waveform, sr, start_sample, end_sample, segment_pad_s=0.0):
    """
    Cắt audio từ start_sample đến end_sample, có pad thêm mỗi bên để tránh VAD cắt sát.
    segment_pad_s: số giây pad thêm ở đầu và cuối (bị giới hạn trong [0, len(waveform)]).
    """
    n_samples = waveform.shape[-1]
    if segment_pad_s > 0:
        pad_samples = int(segment_pad_s * sr)
        start_sample = max(0, start_sample - pad_samples)
        end_sample = min(n_samples, end_sample + pad_samples)
    segment = waveform[:, start_sample:end_sample]
    return segment


def run_asr_for_segments(df: pd.DataFrame, audio_path: str, asr_pipeline, batch_size=BATCH_SIZE, segment_pad_s=DEFAULT_SEGMENT_PAD_S):
    """
    Chạy ASR cho tất cả segments trong DataFrame.
    Trả về (DataFrame với cột transcript, số batch bị lỗi).
    """
    # Load audio file
    waveform, sr = torchaudio.load(audio_path)
    
    # Resample nếu cần
    if sr != TARGET_SR:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)
        waveform = resampler(waveform)
        sr = TARGET_SR
    
    # Nếu stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    
    all_transcripts = [""] * len(df)
    indices = df.index.tolist()
    failed_batches = 0

    for batch_start in tqdm(range(0, len(indices), batch_size), 
                            desc="  ASR batches", leave=False):
        batch_indices = indices[batch_start:batch_start + batch_size]
        batch_rows = df.loc[batch_indices]
        
        temp_files = []
        temp_dir = tempfile.mkdtemp()
        
        try:
            for idx, row in batch_rows.iterrows():
                start_sample = int(row["start_sample"])
                end_sample = int(row["end_sample"])
                segment = extract_audio_segment(waveform, sr, start_sample, end_sample, segment_pad_s=segment_pad_s)
                
                temp_path = os.path.join(temp_dir, f"segment_{idx}.wav")
                torchaudio.save(temp_path, segment, sr)
                temp_files.append((idx, temp_path))
            
            audio_paths = [tf[1] for tf in temp_files]
            langs = [LANG] * len(audio_paths)

            # Try transcribing with decreasing batch sizes on OOM
            current_asr_batch = len(audio_paths)
            while current_asr_batch >= 1:
                try:
                    transcriptions = asr_pipeline.transcribe(audio_paths, lang=langs, batch_size=current_asr_batch)
                    break
                except torch.OutOfMemoryError:
                    logger.warning(
                        "OOM at ASR batch_size=%d (batch_start=%d). Clearing CUDA cache and retrying with batch_size=%d...",
                        current_asr_batch, batch_start, max(1, current_asr_batch // 2),
                    )
                    torch.cuda.empty_cache()
                    current_asr_batch = max(1, current_asr_batch // 2)
                    if current_asr_batch == 1 and len(audio_paths) == 1:
                        # Already at minimum, re-raise
                        raise

            for (idx, _), transcript in zip(temp_files, transcriptions):
                all_transcripts[df.index.get_loc(idx)] = transcript
                
        except Exception as e:
            logger.exception("Error in batch starting at %s: %s", batch_start, e)
            torch.cuda.empty_cache()
            failed_batches += 1
            for idx, _ in temp_files:
                all_transcripts[df.index.get_loc(idx)] = ""
        
        finally:
            for _, temp_path in temp_files:
                if os.path.exists(temp_path):
                    os.remove(temp_path)
            if os.path.exists(temp_dir):
                os.rmdir(temp_dir)

    df["transcript"] = all_transcripts
    return df, failed_batches


def get_output_csv_path(input_filepath: str, output_dir: str) -> str:
    """
    Tạo đường dẫn file CSV output từ tên file input.
    Ví dụ: video_001.m4a -> video_001.csv
    """
    basename = Path(input_filepath).stem  # Lấy tên file không có extension
    output_filename = f"{basename}.csv"
    return os.path.join(output_dir, output_filename)


# File lưu tiến trình (completed/failed) trong output_dir
PROGRESS_FILENAME = "vad_asr_progress.json"


def _progress_path(output_dir: str) -> str:
    return os.path.join(output_dir, PROGRESS_FILENAME)


def load_progress(output_dir: str) -> Tuple[Set[str], List[Dict]]:
    """
    Đọc file tiến trình nếu có. Trả về (set đường dẫn đã hoàn thành, list failed).
    """
    path = _progress_path(output_dir)
    if not os.path.exists(path):
        return set(), []
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        completed = set(os.path.normpath(p) for p in data.get("completed", []))
        failed = data.get("failed", [])
        return completed, failed
    except (json.JSONDecodeError, OSError) as e:
        logger.warning("Could not load progress file %s: %s. Starting fresh.", path, e)
        return set(), []


def save_progress(output_dir: str, completed: Set[str], failed: List[Dict]) -> None:
    """Ghi lại tiến trình (completed, failed) vào file trong output_dir."""
    path = _progress_path(output_dir)
    now = datetime.now().isoformat()
    data = {
        "completed": sorted(completed),
        "failed": failed,
        "last_updated": now,
    }
    try:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
    except OSError as e:
        logger.warning("Could not save progress file %s: %s", path, e)


def discover_audio_files(root_dir: str) -> List[str]:
    """
    Duyệt toàn bộ thư mục con để tìm file audio.
    Ưu tiên .m4a, nhưng cũng chấp nhận các định dạng phổ biến khác.
    """
    m4a_files: List[str] = []
    other_audio_files: List[str] = []

    # Các đuôi audio được hỗ trợ
    AUDIO_EXTS = (".m4a", ".wav", ".flac", ".mp3", ".ogg")

    for dirpath, dirnames, filenames in os.walk(root_dir):
        for name in filenames:
            lower_name = name.lower()
            full_path = os.path.join(dirpath, name)

            if lower_name.endswith(AUDIO_EXTS):
                if lower_name.endswith(".m4a"):
                    m4a_files.append(full_path)
                else:
                    other_audio_files.append(full_path)

    # Nếu có .m4a thì ưu tiên xử lý danh sách đó, ngược lại dùng các định dạng khác
    if m4a_files:
        return sorted(m4a_files)
    return sorted(other_audio_files)


def run_pipeline(
    input_dir: str,
    output_dir: str,
    batch_size: int = BATCH_SIZE,
    max_duration: float = MAX_DURATION,
    min_duration: float = MIN_DURATION,
    max_silence: float = MAX_SILENCE,
    segment_pad_s: float = DEFAULT_SEGMENT_PAD_S,
    device: str = None,
    cache_dir: str = None,
) -> None:
    """
    Chạy toàn bộ pipeline VAD + ASR.

    Args:
        input_dir: Thư mục chứa file audio (m4a, wav, flac, mp3, ogg, ...).
        output_dir: Thư mục xuất file CSV kết quả.
        batch_size: Batch size cho ASR inference.
        max_duration: Độ dài tối đa mỗi segment (giây).
        min_duration: Độ dài tối thiểu mỗi segment (giây).
        segment_pad_s: Pad thêm mỗi bên (đầu/cuối) khi cắt segment (giây).
        device: Device string (vd 'cuda:0', 'cpu'). None = auto-detect.
        cache_dir: Thư mục cache model (Silero VAD hub + fairseq2 ASR). None = dùng mặc định hệ thống.
    """
    # Setup device
    if device:
        torch_device = torch.device(device)
    else:
        torch_device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")

    os.makedirs(output_dir, exist_ok=True)
    log_path = setup_logging(output_dir)
    logger.info("=" * 60)
    logger.info("VAD + ASR Pipeline for Bahnar Audio Files")
    logger.info("=" * 60)
    logger.info("Input directory:  %s", input_dir)
    logger.info("Output directory: %s", output_dir)
    logger.info("Model cache dir:  %s", cache_dir or "(system default)")
    logger.info("Device:           %s", torch_device)
    logger.info("Batch size:       %s", batch_size)
    logger.info("Max duration:     %ss", max_duration)
    logger.info("Min duration:     %ss", min_duration)
    logger.info("Segment pad:      %ss each side", segment_pad_s)
    logger.info("=" * 60)

    file_list = discover_audio_files(input_dir)

    if len(file_list) == 0:
        logger.error("Không tìm thấy file audio nào trong %s", input_dir)
        logger.error("Kiểm tra lại cấu trúc thư mục hoặc tham số input_dir.")
        sys.exit(1)

    completed_set, failed_list = load_progress(output_dir)
    initial_pending = len([fp for fp in file_list if os.path.normpath(fp) not in completed_set])
    logger.info(
        "Found %d audio files total; %d already completed; %d pending (will retry in a loop until done or no progress)",
        len(file_list), len(file_list) - initial_pending, initial_pending,
    )

    vad_model, vad_utils = load_silero_vad(torch_device, cache_dir=cache_dir)

    if cache_dir:
        os.makedirs(cache_dir, exist_ok=True)
        os.environ["FAIRSEQ2_CACHE_DIR"] = cache_dir
        logger.info("fairseq2 ASR cache: %s", cache_dir)
    logger.info("Loading ASR model...")
    from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline
    asr_pipeline = ASRInferencePipeline(model_card=MODEL_CARD, device=torch_device)
    logger.info("ASR model loaded successfully!")

    total_segments = 0
    pass_num = 0

    while True:
        completed_set, failed_list = load_progress(output_dir)
        to_process = [fp for fp in file_list if os.path.normpath(fp) not in completed_set]
        if not to_process:
            if pass_num > 0:
                logger.info("Retry loop finished: all %d file(s) completed.", len(file_list))
            break

        pass_num += 1
        n_completed_before = len(completed_set)
        failed_paths = {os.path.normpath(e["path"]) for e in failed_list}
        retry_in_batch = sum(1 for fp in to_process if os.path.normpath(fp) in failed_paths)
        logger.info(
            "--- Pass %d: %d file(s) to process (%d completed, %d retry after prior failure) ---",
            pass_num, len(to_process), n_completed_before, retry_in_batch,
        )

        for filepath in tqdm(to_process, desc=f"Pass {pass_num}"):
            norm_path = os.path.normpath(filepath)
            output_csv = get_output_csv_path(filepath, output_dir)
            logger.info("%s", "=" * 40)
            logger.info("Processing: %s", os.path.basename(filepath))

            try:
                logger.info("  [1/2] Running VAD...")
                df_vad = process_vad_for_file(
                    filepath, vad_model, vad_utils, torch_device,
                    trim_offset_s=TRIM_OFFSET_S,
                    max_duration=max_duration,
                    min_duration=min_duration,
                    max_silence=max_silence,
                )

                if df_vad is None or len(df_vad) == 0:
                    reason = "No segments detected"
                    logger.warning("No segments detected for %s", filepath)
                    failed_list = [e for e in failed_list if os.path.normpath(e["path"]) != norm_path]
                    failed_list.append({"path": filepath, "reason": reason, "last_run": datetime.now().isoformat()})
                    save_progress(output_dir, completed_set, failed_list)
                    continue

                before_count = len(df_vad)
                df_vad = df_vad[df_vad["duration_s"] <= MAX_DURATION].reset_index(drop=True)
                removed_count = before_count - len(df_vad)
                if removed_count > 0:
                    logger.info("  Removed %d segments with duration > %ss before ASR", removed_count, MAX_DURATION)
                if len(df_vad) == 0:
                    reason = f"All segments longer than MAX_DURATION={MAX_DURATION}s"
                    logger.warning("All segments longer than MAX_DURATION=%ss, skip file.", MAX_DURATION)
                    failed_list = [e for e in failed_list if os.path.normpath(e["path"]) != norm_path]
                    failed_list.append({"path": filepath, "reason": reason, "last_run": datetime.now().isoformat()})
                    save_progress(output_dir, completed_set, failed_list)
                    continue

                logger.info("  Detected %d segments", len(df_vad))

                logger.info("  [2/2] Running ASR...")
                df_with_transcript, failed_batches = run_asr_for_segments(
                    df_vad, filepath, asr_pipeline,
                    batch_size=batch_size, segment_pad_s=segment_pad_s,
                )

                df_with_transcript.to_csv(output_csv, index=False)
                logger.info("  Saved: %s", output_csv)

                if failed_batches > 0:
                    reason = f"{failed_batches} batch(es) failed during ASR (partial result saved)"
                    logger.warning("  WARNING: %s for %s", reason, os.path.basename(filepath))
                    failed_list = [e for e in failed_list if os.path.normpath(e["path"]) != norm_path]
                    failed_list.append({"path": filepath, "reason": reason, "last_run": datetime.now().isoformat()})
                else:
                    completed_set.add(norm_path)
                    total_segments += len(df_with_transcript)
                    failed_list = [e for e in failed_list if os.path.normpath(e["path"]) != norm_path]
                save_progress(output_dir, completed_set, failed_list)

            except Exception as e:
                logger.exception("ERROR processing %s: %s", filepath, e)
                failed_list = [e for e in failed_list if os.path.normpath(e["path"]) != norm_path]
                failed_list.append({"path": filepath, "reason": str(e), "last_run": datetime.now().isoformat()})
                save_progress(output_dir, completed_set, failed_list)
                continue

        n_completed_after = len(completed_set)
        if n_completed_after == n_completed_before:
            logger.warning(
                "Pass %d made no new completions; stopping retry loop (%d file(s) still pending).",
                pass_num,
                len(to_process),
            )
            break

    completed_set, failed_list = load_progress(output_dir)
    processed_files = sum(1 for fp in file_list if os.path.normpath(fp) in completed_set)
    failed_files = [(e["path"], e["reason"]) for e in failed_list]

    logger.info("")
    logger.info("=" * 60)
    logger.info("SUMMARY")
    logger.info("=" * 60)
    logger.info("Total files found:      %d", len(file_list))
    logger.info("Successfully processed: %d", processed_files)
    logger.info("Failed:                 %d", len(failed_files))
    logger.info("Total segments:         %d", total_segments)
    logger.info("Retry passes run:       %d", pass_num)
    logger.info("Output directory:       %s", output_dir)
    logger.info("Log file:               %s", log_path)
    logger.info("Progress file:          %s", _progress_path(output_dir))

    if failed_files:
        logger.info("Failed files:")
        for fpath, reason in failed_files:
            logger.info("  - %s: %s", os.path.basename(fpath), reason)

    logger.info("Done!")


def main():
    parser = argparse.ArgumentParser(
        description="VAD + ASR Pipeline for Bahnar Audio Files",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    python vad_asr_pipeline.py
    python vad_asr_pipeline.py --input_dir ./kaggle_output --output_dir ./results
    python vad_asr_pipeline.py --input_dir ./audio_files --batch_size 16
        """
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=DEFAULT_INPUT_DIR,
        help=f"Thư mục chứa file audio (m4a, wav, flac, mp3, ogg, ...) (default: {DEFAULT_INPUT_DIR})",
    )
    parser.add_argument("--output_dir", type=str, default=DEFAULT_OUTPUT_DIR,
                        help=f"Thư mục xuất file CSV (default: {DEFAULT_OUTPUT_DIR})")
    parser.add_argument("--batch_size", type=int, default=BATCH_SIZE,
                        help=f"Batch size cho ASR (default: {BATCH_SIZE})")
    parser.add_argument("--max_duration", type=float, default=MAX_DURATION,
                        help=f"Max duration mỗi segment (seconds) (default: {MAX_DURATION})")
    parser.add_argument("--min_duration", type=float, default=MIN_DURATION,
                        help=f"Min duration mỗi segment (seconds) (default: {MIN_DURATION})")
    parser.add_argument("--max_silence", type=float, default=MAX_SILENCE,
                        help=f"Max silence giữa speech segments — chia tiếp nếu vượt ngưỡng (seconds) (default: {MAX_SILENCE})")
    parser.add_argument("--segment_pad_s", type=float, default=DEFAULT_SEGMENT_PAD_S,
                        help=f"Pad mỗi bên (đầu/cuối) trước khi cắt segment, giây (default: {DEFAULT_SEGMENT_PAD_S})")
    parser.add_argument("--device", type=str, default=None,
                        help="Device (cuda:0, cuda:1, cpu). Default: auto-detect")
    parser.add_argument("--cache_dir", type=str, default=DEFAULT_MODEL_CACHE_DIR,
                        help=f"Thư mục cache model (Silero VAD + ASR) (default: {DEFAULT_MODEL_CACHE_DIR})")

    args = parser.parse_args()
    run_pipeline(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        batch_size=args.batch_size,
        max_duration=args.max_duration,
        min_duration=args.min_duration,
        max_silence=args.max_silence,
        segment_pad_s=args.segment_pad_s,
        device=args.device,
        cache_dir=args.cache_dir,
    )


if __name__ == "__main__":
    main()

