# VAD_ASR_results/

Pipeline VAD (Voice Activity Detection) + ASR (Automatic Speech Recognition) cho audio tiếng Bahnar.

Folder này chứa hai nhánh dữ liệu phục vụ hai giai đoạn alignment khác nhau.

## Cấu trúc

```
VAD_ASR_results/
├── vad_asr_pipeline.py                # Script VAD + ASR
├── merge_vad_segments.py              # Script gộp segment
│
├── Master/                            # === KẾT QUẢ CUỐI CÙNG ===
│   ├── vad_asr_output/                # Segments gốc (batch cũ)
│   └── vad_asr_output_07_02_2026/     # Segments gốc (batch 07/02)
│
└── Translate/                         # === CHUẨN BỊ CHO ALIGNMENT VÒNG 1 ===
    ├── vad_asr_output_07_02_2026_merged_silence5_tokens512/
    └── vad_asr_output_03_03_2026_merged_silence5_tokens512/
```

## Scripts

### vad_asr_pipeline.py

**Input:** Audio `.m4a` từ `Raw_videos_data/bahnar_processed_*/`

**Output:** `vad_asr_output_*/*.csv` (1 file/video)

**Quy trình:**
1. Load Silero VAD
2. Phát hiện vùng có giọng nói
3. Chia đoạn theo silence (max 38s, min 2s)
4. ASR bằng `omniASR_LLM_7B_v2` (ngôn ngữ: `bdq_Latn`)
5. Xuất CSV với `transcript` (tiếng Bahnar)

### merge_vad_segments.py

**Input:** CSV từ Master/ (đã có `transcript` + `Translation`)

**Output:** CSV trong Translate/ (segments đã gộp)

**Chiến lược gộp:** Bottom-up agglomerative merge
- Gộp 2 đoạn liền kề có khoảng silence nhỏ nhất trước
- Dừng khi tất cả khoảng silence > 5s hoặc segment vượt 512 tokens (Qwen3-4B tokenizer)

## Master vs Translate

| | Master | Translate |
|---|---|---|
| **Vai trò** | Kết quả **cuối cùng** (sau khi có T2TT model) | Bước **chuẩn bị** (trước khi có model) |
| **Segments** | Ngắn, chi tiết (nhiều đoạn/video) | Dài, đã gộp (ít đoạn/video) |
| **Translation** | Dịch bởi T2TT model (chất lượng cao) | Dịch bởi T2TT model (input cho alignment vòng 1) |
| **Dùng cho** | Prompts_2/, alignment vòng 2, train model lần sau | Prompts_1/, alignment vòng 1 |
| **Ví dụ** | 1-11-ts-bana: 47 segments | 162-BANA: 14 segments |

**Workflow:**
1. Chạy ASR → segments gốc
2. T2TT dịch Bahnar→Việt → thêm `Translation`
3. Gộp segments → `Translate/` → alignment vòng 1 (tạo training data)
4. Train T2TT model tốt hơn
5. Inference lại → `Master/` → alignment vòng 2 (kết quả cuối)

## Format CSV

### Master (segments gốc)

```
filename, segment_index, start_sample, end_sample, start_s, end_s,
duration_s, silence_after_s, file_duration_s, transcript, Translation
```

### Translate (segments đã gộp)

```
(cùng columns như Master) + num_tokens, num_original_segments
```

| Column mới | Mô tả |
|------------|-------|
| `num_tokens` | Số tokens (Qwen3-4B tokenizer) của segment gộp |
| `num_original_segments` | Số segments gốc được gộp lại |

## Được dùng bởi

| Script | Đọc từ | Mục đích |
|--------|--------|----------|
| `generate_prompts_batch.py` | Translate/ | Tạo prompt alignment (vòng 1) |
| `generate_prompts_batch.py` | Master/ | Tạo prompt alignment (vòng 2) |
| `backfill_bahnar_transcript.py` | Translate/ | Điền `bahnar_transcript` vào alignment JSON |
| `check_translation_errors.py` | Cả hai | Kiểm tra chất lượng bản dịch |
