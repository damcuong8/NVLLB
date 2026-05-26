# Bahnar Speech-to-Text (S2T) Translation Project

This repository contains the complete pipeline for processing, training, and evaluating a Speech-to-Text (S2T) and Text-to-Text (T2TT) Translation system for the **Bahnar - Vietnamese - English** languages. The project involves automatically mining/aligning datasets from raw videos, processing audio segments, and fine-tuning state-of-the-art multilingual models (like SeamlessM4T v2) with custom optimizer implementations.

## 🔗 Hugging Face Resources

We have open-sourced our processed datasets and finetuned models on Hugging Face:
- **Dataset**: [cuong06/Bahnar_Vietnamese](https://huggingface.co/datasets/cuong06/Bahnar_Vietnamese)
- **Model**: [cuong06/seamlessm4t-v2-Bahnar-Vietnamese](https://huggingface.co/cuong06/seamlessm4t-v2-Bahnar-Vietnamese)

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
