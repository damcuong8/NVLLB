# NVLLB — No Vietnamese Language Left Behind

**NVLLB** is an open effort to bring speech and text technology to every ethnic minority language of Vietnam, so that no Vietnamese language is left behind.

Developed at the **NLP-LLM Lab, Faculty of Information Technology, VNU University of Engineering and Technology (UET)**, led by **Dr. Nguyễn Văn Vinh**. See [Acknowledgements](#-acknowledgements).

> 📣 **We are collecting data!** If you have bilingual text or audio in any ethnic minority language of Vietnam — any amount, large or small — we would love to hear from you. Contributions help us scale annotation to more languages, and the resulting datasets will be released publicly. See the [Call for Datasets](#-call-for-datasets).

## 🌱 First Language Pair: Bahnar - Vietnamese - English

This repository currently contains the complete pipeline for processing, training, and evaluating a Speech-to-Text (S2T) and Text-to-Text (T2TT) Translation system for the **Bahnar - Vietnamese - English** languages, which serves as the first pilot of NVLLB. The project involves automatically mining/aligning datasets from raw videos, processing audio segments, and fine-tuning state-of-the-art multilingual models (like SeamlessM4T v2) with custom optimizer implementations.

## 🔗 Hugging Face Resources

We have open-sourced our processed datasets and finetuned models on Hugging Face:
- **Dataset**: [cuong06/Bahnar_Vietnamese](https://huggingface.co/datasets/cuong06/Bahnar_Vietnamese)
- **Model**: [cuong06/seamlessm4t-v2-Bahnar-Vietnamese](https://huggingface.co/cuong06/seamlessm4t-v2-Bahnar-Vietnamese)

## 📣 Call for Datasets

*Kêu gọi đóng góp dữ liệu — bản tiếng Việt ở phía dưới / Vietnamese version below.*

Most ethnic minority languages of Vietnam have little or no digitized data. The data you contribute will help us **scale our annotation (labeling) pipeline from Bahnar to other languages**, and **we commit to publicly releasing the resulting datasets** (e.g., on Hugging Face) whenever they become available, so the whole community can benefit.

We welcome contributions in **any ethnic minority language or dialect of Vietnam**, in **any quantity**: a few hundred sentences and hundreds of hours of audio are equally valuable to us.

### What we are looking for

| Type | Examples |
| --- | --- |
| **Bilingual / parallel text** | Ethnic language ↔ Vietnamese (or English): translated sentences, bilingual books and textbooks, folk tales, news, dictionaries, glossaries, bilingual subtitles |
| **Audio** | Speech in the ethnic language: read speech, conversations, stories, radio/TV broadcasts, with or without transcripts |
| **Speech + text** | Audio paired with a transcript and/or a Vietnamese translation (the most directly useful for speech translation) |

### Guidelines

- **Tell us the language, dialect and region** the data comes from.
- **Format is flexible.** Text: TXT, CSV/TSV, JSON, XLSX, DOCX, or scanned PDF/images. Audio: WAV, MP3, FLAC, M4A, etc. Raw or partially labeled data is fine.
- **Share only what you have the right to share.** For recordings, speakers should know how the audio will be used and have agreed to it. Please do not send private or sensitive personal information.
- **Tell us about any restrictions.** Because the resulting labeled datasets will be released publicly, please let us know if your data has a license, conditions, or parts that must not be published.
- Contributors will be acknowledged, unless they prefer to stay anonymous.

### How to contribute

- Email **[vinhnv@vnu.edu.vn](mailto:vinhnv@vnu.edu.vn)** (NLP-LLM Lab, UET) with the subject `[NVLLB] Dataset contribution - <language>`.
- Or open an [issue](https://github.com/damcuong8/NVLLB/issues) on this repository. Please share a download link (e.g., Google Drive) rather than attaching large or private files.

### 🇻🇳 Kêu gọi đóng góp dữ liệu (Tiếng Việt)

Phần lớn các ngôn ngữ dân tộc thiểu số của Việt Nam hiện có rất ít hoặc chưa có dữ liệu số hóa. Dự án **NVLLB — No Vietnamese Language Left Behind** (không để ngôn ngữ nào của Việt Nam bị bỏ lại phía sau) kêu gọi cộng đồng đóng góp dữ liệu của **bất kỳ ngôn ngữ hoặc phương ngữ dân tộc nào tại Việt Nam, với bất kỳ số lượng nào**. Vài trăm câu hay vài trăm giờ âm thanh đều có giá trị với chúng tôi.

Dữ liệu đóng góp sẽ giúp chúng tôi **mở rộng quy trình gán nhãn (annotation) từ tiếng Bahnar sang các ngôn ngữ khác**, và **chúng tôi cam kết công bố công khai các bộ dữ liệu thu được** (ví dụ trên Hugging Face) ngay khi có, để cả cộng đồng cùng sử dụng.

**Chúng tôi cần:**

- **Văn bản song ngữ**: ngôn ngữ dân tộc ↔ tiếng Việt (hoặc tiếng Anh), ví dụ câu dịch, sách/giáo trình song ngữ, truyện dân gian, tin tức, từ điển, bảng thuật ngữ, phụ đề song ngữ.
- **Âm thanh (audio)**: giọng nói bằng ngôn ngữ dân tộc, gồm đọc văn bản, hội thoại, kể chuyện, chương trình phát thanh/truyền hình; có hoặc không có bản gỡ băng.
- **Âm thanh kèm văn bản**: audio có bản gỡ băng và/hoặc bản dịch tiếng Việt (hữu ích nhất cho dịch giọng nói).

**Lưu ý:**

- Vui lòng cho biết **ngôn ngữ, phương ngữ và vùng** của dữ liệu.
- Định dạng linh hoạt: văn bản (TXT, CSV/TSV, JSON, XLSX, DOCX, PDF/ảnh scan), âm thanh (WAV, MP3, FLAC, M4A, ...). Dữ liệu thô hoặc gán nhãn chưa đầy đủ vẫn được chấp nhận.
- Chỉ chia sẻ dữ liệu mà bạn có quyền chia sẻ. Với bản ghi âm, người nói cần biết mục đích sử dụng và đồng ý. Vui lòng không gửi thông tin cá nhân nhạy cảm.
- Vì các bộ dữ liệu đã gán nhãn sẽ được công bố công khai, vui lòng cho chúng tôi biết nếu dữ liệu của bạn có giấy phép, điều kiện hoặc phần nào không được phép công bố.
- Người đóng góp sẽ được ghi nhận, trừ khi bạn muốn ẩn danh.

**Cách đóng góp:** gửi email tới **[vinhnv@vnu.edu.vn](mailto:vinhnv@vnu.edu.vn)** (NLP-LLM Lab, UET) với tiêu đề `[NVLLB] Dataset contribution - <ngôn ngữ>`, hoặc mở [issue](https://github.com/damcuong8/NVLLB/issues) trên repo này và gửi kèm đường dẫn tải dữ liệu (ví dụ Google Drive).

## 📂 Repository Structure

The project is divided into two primary sub-systems: **Data Processing (`Bahnar_data`)** and **Model Training/Inference (`src`)**.

### 1. `Bahnar_data/` - Dataset Mining & Preparation
This directory manages the end-to-end data pipeline, from raw video ingestion to creating fully aligned and translated CSV datasets ready for training.
> **Note**: For detailed information about data processing, please refer to the dedicated [Bahnar_data README](Bahnar_data/README.md).

*   **`Raw_videos_data/`**: Scripts and pipelines for fetching and managing raw video files (e.g., from YouTube, Gia Lai TV).
*   **`VideoSubFinder/` & `OCR_results/`**: Tools and outputs for extracting hardcoded subtitles from videos using Optical Character Recognition (OCR).
*   **`VAD_ASR_results/`**: Voice Activity Detection (VAD) and Automatic Speech Recognition (ASR) outputs.
*   **Alignment & Translation Scripts**: 
    *   `gemini_align_call.py`, `run_vi_en_full_pipeline.py`: Scripts leveraging LLMs (Gemini/Vertex AI) to intelligently align OCR text with audio segments and translate between Bahnar, Vietnamese, and English.
    *   `json_to_audio_csv.py`, `merge_translations.py`: Tools to compile the processed chunks into final dataset manifests.
*   **`final_dataset/`**: The ultimate destination for the processed, cleaned, and split datasets (train/val/test) used by the model trainers.

### 2. `src/` - Model Architecture & Training
This directory contains the deep learning source code for fine-tuning the models.

*   **`seamlessM4T_v2/`**: The core implementation for fine-tuning the **SeamlessM4T v2** architecture.
    *   **Training Scripts**: `train_single.py`, `train_dist.py`, `train.py` for single-GPU or distributed Multi-GPU Finetuning.
    *   **Trainer & Optimization**: Custom `CurriculumTrainer` (`trainer.py`), specialized optimization combining Muon and AdamW (`optimizer_utils.py`), and curriculum learning stages (`curriculum_stages.py`).
    *   **Architecture Modifications**: `seamlessm4t_v2.py`, `seamless_m4t_v2_config.py` for custom attention and architectural tweaks.
    *   **Evaluation**: `evaluation.py`, `run_evaluation.py` for calculating BLEU, chrF++, and other metrics on test sets.
    *   **Deployment**: `demo_app.py` for inference UI and `upload_hf.py` to push finetuned checkpoints to the Hugging Face Hub.

---

## ⚙️ Environment Setup & Configuration

1. **Install Dependencies**: Ensure you have Python installed, then install all required packages via the provided requirements file:
   ```bash
   pip install -r requirements.txt
   ```
   *(Note: The `requirements.txt` is a comprehensive list that includes dependencies for both the data processing pipelines in `Bahnar_data/` and the model training/inference scripts in `src/`, ensuring compatibility with Torch 2.1.0, CUDA 12, Flash Attention, and Gradio).*

## 🚀 Quick Start (Training SeamlessM4T)

1. Ensure your dataset manifests are correctly generated via the `Bahnar_data/` pipeline.
2. Navigate to the model directory:
   ```bash
   cd src/seamlessM4T_v2
   ```
3. Configure your training hyperparameters in `configs.py`.
4. Launch the training script:
   ```bash
   python train_single.py 
   # or for multi-GPU:
   torchrun --nproc_per_node=2 train_dist.py
   ```
   > **Note**: Multi-GPU training is currently optimized for up to 2 GPUs. Scaling beyond 2 GPUs has not been fully optimized yet.

## 🎙️ Running the Web Demo

You can easily test the trained Speech-to-Text model via a Gradio web interface.

1. Navigate to the model directory:
   ```bash
   cd src/seamlessM4T_v2
   ```
2. Run the demo application:
   ```bash
   python demo_app.py
   ```
3. Open the provided `localhost` URL in your web browser. You can record audio via your microphone or upload Bahnar audio files to receive Vietnamese text translations.

---

## 🙏 Acknowledgements

NVLLB is developed at the **NLP-LLM Lab**, Faculty of Information Technology, VNU University of Engineering and Technology (UET), Vietnam National University, Hanoi.

- **Lab lead / supervisor**: Dr. Nguyễn Văn Vinh, Lecturer, Faculty of Information Technology, UET — [vinhnv@vnu.edu.vn](mailto:vinhnv@vnu.edu.vn)

### 📚 References

The models, datasets, video sources, tools, and papers used in this project (SeamlessM4T v2, Omnilingual ASR, BARTBahnar, VideoSubFinder, Silero VAD, and others) are listed in [`references/README.md`](references/README.md).

### Citation

If you use this code, dataset, or model, please cite this repository:

```bibtex
@misc{nvllb2026,
  title        = {{NVLLB}: No Vietnamese Language Left Behind},
  author       = {{NLP-LLM Lab, VNU University of Engineering and Technology}},
  year         = {2026},
  howpublished = {\url{https://github.com/damcuong8/NVLLB}}
}
```
