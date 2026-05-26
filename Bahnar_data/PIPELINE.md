# Pipeline Gán Nhãn Bán Tự Động — Bahnar Speech-to-Text

## Sơ đồ tổng quan

```mermaid
flowchart LR
    subgraph INPUT["📥 Đầu vào"]
        A["🎬 Video đầu vào\n(Tiếng Bahnar +\nphụ đề tiếng Việt)"]
    end

    subgraph EXTRACT["Phase 1: Trích xuất"]
        B["🔊 Tách audio\n(16kHz, FLAC)"]
        C["🖼️ VideoSubFinder\ntrích khung hình\nphụ đề"]
    end

    subgraph RECOGNIZE["Phase 2: Nhận dạng"]
        D["🎙️ Silero VAD\nChia đoạn âm thanh\n(đệ quy theo khoảng lặng)"]
        E["📝 OmniASR-LLM-7B\nASR → văn bản Bahnar\nD_ASR = {(aᵢ, bᵢ, tᵢ)}"]
        F["👁️ Chandra 9B OCR\nphụ đề → văn bản Việt\nD_OCR = {(oₖ, τₖ)}"]
    end

    subgraph TRANSLATE_R1["Phase 3: Dịch sơ bộ"]
        G["🔄 MT₁: f_θ⁰(bᵢ) → yᵢᵈ⁰\n(Qwen3.5-4B LoRA\ntrained on D₀)"]
    end

    subgraph ALIGN_R1["Phase 4: Căn chỉnh vòng 1"]
        H["🤖 Gemini LLM\ncăn chỉnh vòng 1\n(yᵢᵈ⁰ + D_OCR) → D₁"]
    end

    subgraph CLEAN["Phase 5: Làm sạch & Gộp"]
        I["📋 Gộp đoạn ngắn\nD₁ → D₂ = {(b'ⱼ, ỹⱼ'ᵛⁱ)}\n(làm mượt nhiễu cục bộ)"]
    end

    subgraph RETRAIN["Phase 6: Huấn luyện lại"]
        J["🧠 Train f_θ\ntrên D₂ ∪ D₀\n→ model MT₂"]
        J2["🔁 Suy diễn lại\nyᵢᵈ = f_θ(bᵢ)\ntrên D₁ gốc"]
    end

    subgraph ALIGN_R2["Phase 7: Căn chỉnh vòng 2"]
        K["🤖 Gemini LLM\ncăn chỉnh vòng 2\n(yᵢᵈ + D_OCR)"]
    end

    subgraph FINAL["Phase 8: Hoàn thiện"]
        L["🌐 Dịch Việt → Anh\n(Gemini, pivot cho KD)"]
        M["📦 Bộ dữ liệu\ncuối cùng"]
    end

    A --> B
    A --> C
    B --> D --> E
    C --> F
    E --> G
    G --> H
    F --> H
    H --> I
    I --> J
    J --> J2
    E -.->|"bᵢ gốc từ D₁"| J2
    J2 --> K
    F --> K
    K --> L --> M

    classDef input fill:#e8f4fd,stroke:#4a90d9,stroke-width:2px,color:#1a3a5c
    classDef extract fill:#fff3e0,stroke:#f5a623,stroke-width:2px,color:#5c3a0a
    classDef recognize fill:#e8f5e9,stroke:#4caf50,stroke-width:2px,color:#1b5e20
    classDef translate fill:#fce4ec,stroke:#e91e63,stroke-width:2px,color:#880e4f
    classDef align fill:#f3e5f5,stroke:#9c27b0,stroke-width:2px,color:#4a148c
    classDef clean fill:#e0f7fa,stroke:#00bcd4,stroke-width:2px,color:#006064
    classDef retrain fill:#fff9c4,stroke:#fbc02d,stroke-width:2px,color:#5c4a00
    classDef final fill:#e8eaf6,stroke:#3f51b5,stroke-width:2px,color:#1a237e

    class A input
    class B,C extract
    class D,E,F recognize
    class G translate
    class H,K align
    class I clean
    class J,J2 retrain
    class L,M final
```

## Mô tả chi tiết từng bước

### Phase 1 — Thu thập & Trích xuất (`Raw_videos_data/`)

Dữ liệu được thu thập từ các video tiếng Bahnar có phụ đề tiếng Việt (hardcoded subtitle) từ truyền hình địa phương (Gia Lai TV) và YouTube (VTV5). Hệ thống thực hiện:

- **Tách audio**: Trích xuất audio mono, resample 16kHz, lưu định dạng FLAC (nén lossless).
- **Trích khung hình phụ đề**: Dùng VideoSubFinder phát hiện các frame chứa phụ đề kèm mốc thời gian, chuyển sang ảnh trắng đen (binary images) đã loại nền và nhiễu.

| Script | Vai trò |
|--------|---------|
| `run_all.py`, `pipeline_gialaitv.py` | Orchestrator crawl & xử lý |
| `process_bahnar.py` | Tách audio + trích khung hình phụ đề |
| `crawl_playlist_yt.py` | Crawl YouTube playlists |

### Phase 2 — Nhận dạng (`VAD_ASR_results/`, `OCR_results/`)

#### 2a. VAD + ASR → D_ASR

Sử dụng **Silero VAD** để phát hiện vùng speech, sau đó chia đoạn đệ quy dựa trên khoảng lặng với các ràng buộc:
- Tối đa 45 giây, tối thiểu 1.5 giây mỗi đoạn
- Khoảng lặng nội tại > 1.5 giây → tiếp tục chia nhỏ
- Ưu tiên cắt tại khoảng lặng dài nhất

Các đoạn sau đó được đưa vào **OmniASR-LLM-7B-v2** (~7B params, fp32, ~30GB VRAM) để nhận dạng tiếng Bahnar:

> **D_ASR** = {(aᵢ, bᵢ, tᵢˢᵗᵃʳᵗ, tᵢᵉⁿᵈ)} — với aᵢ là đoạn audio, bᵢ là văn bản Bahnar, tᵢ là khoảng thời gian.

#### 2b. OCR → D_OCR

Sử dụng **Chandra (Qwen3VL) 9B** (bf16, ~20GB VRAM) để đọc khung hình phụ đề:

> **D_OCR** = {(oₖ, τₖˢᵗᵃʳᵗ, τₖᵉⁿᵈ)} — với oₖ là văn bản tiếng Việt, τₖ là khoảng thời gian hiển thị phụ đề.

| Script | Vai trò |
|--------|---------|
| `vad_asr_pipeline.py` | VAD + ASR pipeline |
| `batch_ocr_all_videos.py` | OCR phụ đề |

### Phase 3 — Dịch sơ bộ Bahnar → Việt (`T2TT_bdq-vie/`)

Sử dụng mô hình dịch ban đầu **f_θ⁽⁰⁾** (Qwen3.5-4B + LoRA), được fine-tune trên tập **D₀** (~53.000 cặp câu Bahnar–Việt từ BARTBahnar):

> **yᵢᵈ⁰ = f_θ⁽⁰⁾(bᵢ)** — bản dịch sơ bộ tiếng Việt cho mỗi đoạn Bahnar.

| Script | Vai trò |
|--------|---------|
| `translate_transcript.py` | Dịch batch văn bản Bahnar → Việt |

### Phase 4 — Căn chỉnh vòng 1 bằng LLM

Kết hợp bản dịch **yᵢᵈ⁰** (kế thừa khoảng thời gian tᵢ từ đoạn audio aᵢ) với tập phụ đề **D_OCR** (kèm khoảng thời gian τₖ) để xây dựng prompt gửi tới **Gemini 3 Flash Preview / Gemini 3.1 Flash-Lite Preview**.

Mô hình LLM khai thác đồng thời:
- **Quan hệ ngữ nghĩa** giữa bản dịch MT và phụ đề OCR
- **Tương quan thời gian** giữa các nguồn dữ liệu

> **Không sử dụng văn bản ASR tiếng Bahnar** trong prompt căn chỉnh — vì LLM khó hiểu ngữ nghĩa tiếng Bahnar trực tiếp, dẫn đến căn chỉnh chủ yếu dựa vào thời gian và dễ sai lệch.

Đầu ra: **A = {(i, ỹᵢᵛⁱ)}** → Tập dữ liệu **D₁ = {(aᵢ, bᵢ, ỹᵢᵛⁱ)}** với ỹᵢᵛⁱ là nhãn tiếng Việt đã được căn chỉnh, chuẩn hóa ngữ cảnh, loại bỏ dư thừa và sửa lỗi chính tả.

| Script | Vai trò |
|--------|---------|
| `generate_prompts_first_align.py` | Tạo prompt từ MT₁ + OCR |
| `gemini_align_call.py` | Gọi Gemini API (Vertex AI batch) |

### Phase 5 — Làm sạch & Gộp

Do nhãn ỹᵢᵛⁱ được căn chỉnh tự động, tập D₁ có thể chứa nhiễu ở mức đoạn ngắn. Hệ thống gộp các đoạn ngắn liên tiếp dựa trên tính liên tục về nội dung và thời gian:

> **D₂ = {(b'ⱼ, ỹⱼ'ᵛⁱ)}** — trong đó b'ⱼ là chuỗi hợp nhất nhiều đoạn Bahnar liên tiếp, ỹⱼ'ᵛⁱ là nhãn tiếng Việt tương ứng.

Việc chuyển từ D₁ → D₂ giúp **làm mượt sai lệch cục bộ** và cung cấp ngữ cảnh rộng hơn, cải thiện chất lượng nhãn trên đoạn ngắn.

| Script | Vai trò |
|--------|---------|
| `json_to_audio_csv.py` | Xử lý kết quả JSON align → manifest CSV |
| `merge_vad_segments.py` | Gộp các segment ngắn liên tiếp |

### Phase 6 — Huấn luyện lại & Suy diễn (`T2TT_bdq-vie/`)

#### 6a. Huấn luyện mô hình MT₂

Fine-tune lại **f_θ** (Qwen3.5-4B + LoRA) trên **D₂ ∪ D₀**. Việc huấn luyện trên cả dữ liệu gộp (ngữ cảnh dài) và dữ liệu gốc giúp mô hình:
- Cải thiện tính nhất quán bản dịch
- Học tốt hơn ánh xạ ngữ nghĩa Bahnar ↔ Việt

#### 6b. Suy diễn lại trên D₁ gốc

Dùng model MT₂ mới suy diễn lại trên các đoạn văn bản Bahnar ban đầu trong D₁:

> **yᵢᵈ = f_θ(bᵢ)** — bản dịch cập nhật, nhất quán và chính xác hơn yᵢᵈ⁰ ban đầu.

⚠️ *Hiện chưa có đường dẫn tự động từ phase huấn luyện sang suy diễn — cần chạy thủ công.*

| Script | Vai trò |
|--------|---------|
| `train.py`, `train_kd.py` | Huấn luyện model T2TT |
| `translate_transcript.py` | Suy diễn lại ASR gốc bằng model mới |

### Phase 7 — Căn chỉnh vòng 2 bằng LLM

Các cặp (bᵢ, yᵢᵈ) được đưa trở lại bước căn chỉnh. Bản dịch cải thiện **yᵢᵈ** đóng vai trò tín hiệu ngữ nghĩa mạnh hơn, giúp LLM xác định chính xác hơn mối quan hệ giữa đoạn Bahnar và phụ đề tiếng Việt.

> Toàn bộ quy trình là một **cơ chế hiệu chỉnh lặp (iterative refinement)**: tập dữ liệu và mô hình được cải thiện đồng thời qua từng vòng xử lý.

| Script | Vai trò |
|--------|---------|
| `phase4_phase5_pipeline.py` | Orchestrator vòng 2 |
| `generate_prompts_final_align.py` | Tạo prompt từ MT₂ + OCR |
| `gemini_align_call.py` | Gọi Gemini API |

### Phase 8 — Hoàn thiện & Dịch Việt → Anh

Nhằm phục vụ phương pháp huấn luyện **knowledge distillation theo hướng pivot**, phần văn bản tiếng Việt sau căn chỉnh được dịch sang tiếng Anh bằng **Gemini 3 Flash Preview / Gemini 3.1 Flash-Lite Preview**. Việc bổ sung ngôn ngữ trung gian (pivot) cho phép khai thác các mô hình mạnh ở cặp Việt–Anh, hỗ trợ cải thiện chất lượng mô hình S2T Bahnar–Việt.

| Script | Vai trò |
|--------|---------|
| `run_vi_en_full_pipeline.py` | Pipeline dịch Việt → Anh (batch Gemini) |
| `run_backfill_to_prompts.py` | Backfill CSV + cắt audio + prompt |
| `merge_translations.py` | Gộp bản dịch Anh vào manifest cuối |

---

> **Ý tưởng cốt lõi**: Pipeline dùng vòng lặp *bootstrap* (hiệu chỉnh lặp) — model dịch sơ bộ giúp tạo data được căn chỉnh, data căn chỉnh lại huấn luyện model tốt hơn, model tốt hơn lại tạo bản dịch chính xác hơn cho vòng căn chỉnh tiếp theo.
