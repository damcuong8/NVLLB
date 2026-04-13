import os
import tempfile

import torch
import torchaudio
import pandas as pd

from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

# ===== Cấu hình cần chỉnh cho đúng =====
CSV_PATH = "./Bahnar_data/vad_asr_output/Tong-hop-BAHNAR_5_1_2026_TL3039_new_vad_asr.csv"
AUDIO_ROOT = "./Bahnar_data"  # thư mục chứa file .m4a
LANG = "bdq_Latn"
TARGET_SR = 16000

# Chỉ test các segment_index từ 48 đến 60 (ứng với dòng 50–62 bạn trích)
SEG_START = 48
SEG_END = 60

def main():
    # Đọc CSV
    df = pd.read_csv(CSV_PATH)
    # Lọc các segment quan tâm
    df_sub = df[(df["segment_index"] >= SEG_START) & (df["segment_index"] <= SEG_END)].copy()
    df_sub = df_sub.sort_values("segment_index").reset_index(drop=True)

    if df_sub.empty:
        print("Không tìm thấy segment nào trong khoảng segment_index đã chỉ định.")
        return

    # Lấy tên file audio từ cột filename
    audio_filename = df_sub["filename"].iloc[0]
    audio_path = os.path.join(AUDIO_ROOT, audio_filename)
    print(f"Audio file: {audio_path}")

    # Load audio gốc
    waveform, sr = torchaudio.load(audio_path)

    # Resample nếu cần
    if sr != TARGET_SR:
        resampler = torchaudio.transforms.Resample(orig_freq=sr, new_freq=TARGET_SR)
        waveform = resampler(waveform)
        sr = TARGET_SR

    # Stereo -> mono
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    # Khởi tạo ASR
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    asr_pipeline = ASRInferencePipeline(
        model_card="omniASR_LLM_3B_v2", device=device
    )

    # Tạo thư mục tạm chứa các đoạn cắt
    tmp_dir = tempfile.mkdtemp()
    print(f"Tạm lưu segments ở: {tmp_dir}")

    try:
        segment_paths = []
        seg_ids = []

        # Cắt và lưu từng segment
        for _, row in df_sub.iterrows():
            seg_idx = int(row["segment_index"])
            start_sample = int(row["start_sample"])
            end_sample = int(row["end_sample"])

            segment = waveform[:, start_sample:end_sample]
            seg_path = os.path.join(tmp_dir, f"segment_{seg_idx}.wav")
            torchaudio.save(seg_path, segment, sr)

            segment_paths.append(seg_path)
            seg_ids.append(seg_idx)

        # ASR từng segment một để dễ debug lỗi
        for seg_idx, seg_path in zip(seg_ids, segment_paths):
            print("=" * 40)
            print(f"segment_index: {seg_idx}")
            print(f"  path: {seg_path}")

            if not os.path.exists(seg_path):
                print("  --> File không tồn tại, bỏ qua.")
                continue

            try:
                # (tuỳ chọn) kiểm tra không rỗng
                wf, sr_loaded = torchaudio.load(seg_path)
                if wf.numel() == 0:
                    print("  --> Segment rỗng, bỏ qua.")
                    continue

                transcript = asr_pipeline.transcribe(
                    [seg_path], lang=[LANG], batch_size=1
                )[0]
                print(f"Transcript: {transcript}")
            except Exception as e:
                print(f"  --> LỖI ASR cho segment {seg_idx}: {e}")

    finally:
        # Xoá file tạm
        for p in segment_paths:
            if os.path.exists(p):
                os.remove(p)
        if os.path.exists(tmp_dir):
            os.rmdir(tmp_dir)

if __name__ == "__main__":
    main()