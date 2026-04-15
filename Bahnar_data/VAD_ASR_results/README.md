# VAD_ASR_results/

Pipeline VAD (Silero) + ASR (omnilingual / `omniASR_LLM_7B_v2`) cho audio tiếng Bahnar (`bdq_Latn`), rồi tùy chọn dịch T2TT và gộp segment cho alignment.

## Cấu trúc thư mục

```
VAD_ASR_results/
├── vad_asr_pipeline.py          # VAD + ASR → CSV (segments gốc)
├── vad_asr_merge_pipeline.py    # Gộp: VAD+ASR → translate → merge (có resume theo phase)
├── merge_vad_segments.py        # Chỉ bước gộp segment (token + silence)
├── backfill_translate.py        # Dịch lại / điền cột Translation trên CSV có sẵn
├── run_full_pipeline.sh         # Shell: Phase 1 (VAD+ASR, env omniasr) + Phase 2 (translate+merge, env s2t)
├── run_asr_if_free.sh         # Chờ GPU rồi chạy vad_asr_pipeline.py
├── exclude.txt                  # (tuỳ dự án) danh sách bỏ qua
├── model_cache/                 # Cache VAD+ASR (có thể trỏ bằng --cache_dir)
│
├── Master/                      # Output VAD+ASR: segments ngắn, 1 CSV / file nguồn
│   └── vad_asr_output_<DATE_TAG>/
│
└── Translate/                   # CSV đã dịch + đã gộp (ít segment hơn)
    └── vad_asr_output_merged_silence<s>s_tokens<n>_<DATE_TAG>/
```

Tên thư mục con thường gắn `DATE_TAG` hoặc mô tả batch (ví dụ `07_02_2026`). `run_full_pipeline.sh` và `vad_asr_merge_pipeline.py` có biến `DATE_TAG` mặc định — đổi khi chạy batch mới.

## Chạy nhanh

**Toàn pipeline (khuyến nghị):** chỉnh `DATE_TAG` / đường dẫn trong `run_full_pipeline.sh`, rồi:

```bash
bash run_full_pipeline.sh --run_vad_asr          # có Phase 1 VAD+ASR
bash run_full_pipeline.sh --skip_vad_asr         # chỉ translate + merge (CSV đã có trong Master/)
```

**Chỉ VAD + ASR:**

```bash
python vad_asr_pipeline.py --input_dir /path/to/audio --output_dir /path/to/Master/vad_asr_output_TAG
```

**Chuỗi merge (VAD+ASR + dịch + gộp) trong một lệnh Python:**

```bash
python vad_asr_merge_pipeline.py \
  --input_dir /path/to/m4a \
  --vad_asr_dir /path/to/Master/vad_asr_output_TAG \
  --output_dir /path/to/Translate/merged_... \
  --model_dir /path/to/t2tt_checkpoint
# --skip_vad_asr / --skip_translate khi resume
```

**ASR khi GPU rảnh:**

```bash
bash run_asr_if_free.sh --input_dir ... --output_dir ...   # tham số extra truyền vào vad_asr_pipeline.py
```

## vad_asr_pipeline.py

| | |
|---|---|
| **Input** | Thư mục audio: `.m4a`, `.wav`, `.flac`, `.mp3`, `.ogg`, … |
| **Output** | Mỗi file nguồn → một `{stem}.csv` trong `--output_dir` |

**Luồng xử lý**

1. Silero VAD trên waveform (sau khi trim đầu file theo `TRIM_OFFSET_S` trong code).
2. Chia segment theo khoảng lặng giữa các vùng speech (đệ quy, ưu tiên silence dài và gần giữa đoạn):
   - `max_duration` (mặc định 38 s): đoạn không được dài hơn ngưỡng này (trừ khi không thể chia mà vẫn thỏa `min_duration` hai bên).
   - `min_duration` (mặc định 2 s): mỗi nhánh sau khi cắt phải đủ dài.
   - `max_silence` (mặc định 2 s): ngay cả khi đoạn đã ≤ `max_duration`, nếu còn silence **giữa** các speech segment > ngưỡng này thì vẫn cố gắng chia tiếp (tránh một CSV chứa hai “cụm” cách nhau quá xa).
3. ASR bằng `omnilingual_asr` / card `omniASR_LLM_7B_v2`.
4. Ghi CSV có `transcript` (Bahnar).

**Resume:** trong `output_dir` có `vad_asr_progress.json` — file đã `completed` được bỏ qua; file từng `failed` được chạy lại.

**Tham số CLI chính:** `--batch_size`, `--max_duration`, `--min_duration`, `--max_silence`, `--segment_pad_s`, `--device`, `--cache_dir`.

## vad_asr_merge_pipeline.py

Ba phase (có thể tắt từng phần):

1. **VAD + ASR** — gọi `vad_asr_pipeline.run_pipeline` (cùng bộ tham số `max_duration` / `min_duration` / `max_silence`).
2. **Dịch** — `translate_transcript` (repo `T2TT_bdq-vie`), thêm cột `Translation`.
3. **Gộp** — `merge_vad_segments.run_merge`.

Có file progress JSON theo phase để resume. Cache ASR tách với cache T2TT (`--asr_cache_dir`).

## merge_vad_segments.py

**Input:** CSV đã có `transcript` và `Translation`.

**Output:** CSV đã gộp (thêm `num_tokens`, `num_original_segments`).

**Chiến lược:** gộp bottom-up — ưu tiên cặp liền kề có silence nhỏ nhất; dừng khi mọi khoảng silence giữa segment > ngưỡng (mặc định 5 s) hoặc segment vượt giới hạn token (mặc định 512, tokenizer `unsloth/Qwen3.5-4B`).

## Master vs Translate

| | Master | Translate |
|---|---|---|
| **Vai trò** | Kết quả ASR (và thường dịch) **theo segment gốc** | Segment **đã gộp** cho bước alignment / ít dòng hơn |
| **Độ chi tiết** | Nhiều đoạn / video | Ít đoạn / video |
| **Điển hình** | `vad_asr_output_<TAG>/` | `vad_asr_output_merged_silence5.0s_tokens512_<TAG>/` |

Workflow khái niệm: ASR → (T2TT) → gộp → dùng cho alignment / training; có thể lặp với model tốt hơn và xuất lại Master.

## Định dạng CSV

**Master (segments gốc):**

`filename`, `segment_index`, `start_sample`, `end_sample`, `start_s`, `end_s`, `duration_s`, `silence_after_s`, `file_duration_s`, `transcript`, `Translation` (sau bước dịch).

**Translate (đã gộp):** cùng các cột trên, thêm:

| Cột | Mô tả |
|-----|--------|
| `num_tokens` | Số token (tokenizer merge) của transcript gộp |
| `num_original_segments` | Số dòng segment gốc đã gộp |

## Script khác trong repo liên quan

| Script (thư mục cha `Bahnar_data/`) | Đọc từ | Ghi chú |
|-------------------------------------|--------|---------|
| `generate_prompts_batch.py` | `Translate/` hoặc `Master/` | Prompt cho alignment (vòng 1 / 2 tuỳ cấu hình) |
| `VAD_ASR_results/backfill_translate.py` | CSV trong Master hoặc Translate | Dịch / sửa lại cột `Translation` |
| `translation_qa.py` | Thư mục CSV có cột `Translation` | QA dịch trên CSV (báo cáo, không fail pipeline) |

Đường dẫn input/output cụ thể tuỳ máy — truyền đúng thư mục khi chạy lệnh.
