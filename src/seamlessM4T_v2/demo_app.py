#!/usr/bin/env python3
"""Gradio demo for Bahnar speech to Vietnamese translation."""

from __future__ import annotations

import inspect
import logging
import os
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any

import gradio as gr
import torch
import torchaudio
from transformers import AutoProcessor, GenerationConfig, SeamlessM4TFeatureExtractor

from checkpoint_utils import load_checkpoint
from configs import TrainingConfig
from model_utils import load_pretrained_model


LOGGER = logging.getLogger(__name__)

APP_TITLE = "Bahnar-Vietnamese Speech Translation"
TARGET_LANG = "vie"
TARGET_SAMPLE_RATE = 16_000
MAX_AUDIO_SECONDS = 45.0
DEFAULT_CHECKPOINT = (
    "/home/uet/cuongdam/S2T/seamlessM4T_v2_muon_2/"
    "no_adapter_dropout/checkpoint-3600"
)
TRAIN_AUDIO_EXAMPLES = [
    [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/"
        "Bahnar_audio_flac/New_Testament/1CO/1CO_01_001.flac"
    ],
    [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/"
        "Bahnar_audio_flac/New_Testament/1CO/1CO_01_002.flac"
    ],
    [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/"
        "Bahnar_audio_flac/New_Testament/1CO/1CO_01_003.flac"
    ],
    [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/"
        "Bahnar_audio_flac/New_Testament/1CO/1CO_01_004.flac"
    ],
]


@dataclass(frozen=True)
class DemoPipeline:
    model: torch.nn.Module
    processor: Any
    feature_extractor: SeamlessM4TFeatureExtractor
    device: torch.device
    checkpoint_path: str
    checkpoint_metadata: dict[str, Any]


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    raw_value = os.getenv(name)
    if raw_value is None:
        return default
    try:
        value = int(raw_value)
    except ValueError:
        LOGGER.warning("Invalid %s=%r; using default %s", name, raw_value, default)
        return default
    return max(minimum, min(maximum, value))


def _checkpoint_path() -> str:
    return os.getenv("DEMO_CHECKPOINT", DEFAULT_CHECKPOINT)


def _build_inference_config() -> TrainingConfig:
    config = TrainingConfig(
        use_kd=False,
        use_token_kd=False,
        use_encoder_kd=False,
    )
    config.use_wandb = False
    config.world_size = 1
    config.local_rank = 0
    config.gradient_checkpointing = False
    config.use_torch_compile = False
    config.use_torch_compile_teacher = False
    config.save_optimizer_state = False
    return config


def _local_model_source(config: TrainingConfig) -> tuple[str, bool]:
    local_path = getattr(config, "model_name_or_path", "")
    if local_path and Path(local_path).exists():
        return local_path, True
    return getattr(config, "hf_repo_id", "facebook/seamless-m4t-v2-large"), False


def _load_processor(config: TrainingConfig) -> Any:
    source, local_files_only = _local_model_source(config)
    try:
        return AutoProcessor.from_pretrained(
            source,
            local_files_only=local_files_only,
            token=None if local_files_only else os.getenv("HF_TOKEN") or None,
        )
    except Exception:
        if not local_files_only:
            raise
        LOGGER.warning("Falling back to %s processor", config.hf_repo_id, exc_info=True)
        return AutoProcessor.from_pretrained(
            config.hf_repo_id,
            token=os.getenv("HF_TOKEN") or None,
        )


def _load_generation_config(config: TrainingConfig) -> GenerationConfig | None:
    source, local_files_only = _local_model_source(config)
    try:
        return GenerationConfig.from_pretrained(
            source,
            local_files_only=local_files_only,
            token=None if local_files_only else os.getenv("HF_TOKEN") or None,
        )
    except Exception:
        if not local_files_only:
            LOGGER.warning("Could not load generation config from %s", source, exc_info=True)
            return None
        try:
            return GenerationConfig.from_pretrained(
                config.hf_repo_id,
                token=os.getenv("HF_TOKEN") or None,
            )
        except Exception:
            LOGGER.warning("Could not load fallback generation config", exc_info=True)
            return None


@lru_cache(maxsize=1)
def _load_pipeline(checkpoint_path: str) -> DemoPipeline:
    checkpoint = Path(checkpoint_path).expanduser()
    if not checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint}")

    config = _build_inference_config()
    model, _, _ = load_pretrained_model(config)
    metadata = load_checkpoint(
        checkpoint_path=str(checkpoint),
        model=model,
        strict=True,
        config=config,
    )

    generation_config = _load_generation_config(config)
    if generation_config is not None:
        model.generation_config = generation_config

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True

    model = model.to(device)
    model.eval()

    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=TARGET_SAMPLE_RATE,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )

    return DemoPipeline(
        model=model,
        processor=_load_processor(config),
        feature_extractor=feature_extractor,
        device=device,
        checkpoint_path=str(checkpoint),
        checkpoint_metadata=metadata or {},
    )


def _prepare_audio(audio_path: str | None) -> tuple[torch.Tensor, float]:
    if not audio_path:
        raise gr.Error("Please upload or record a Bahnar audio sample.")

    path = Path(audio_path)
    if not path.is_file():
        raise gr.Error(f"Audio file not found: {path}")

    try:
        waveform, sample_rate = torchaudio.load(str(path))
    except Exception as exc:
        raise gr.Error(f"Unable to read audio file: {exc}") from exc

    if waveform.numel() == 0:
        raise gr.Error("The selected audio file is empty.")

    duration_seconds = float(waveform.shape[-1]) / float(sample_rate)
    if duration_seconds > MAX_AUDIO_SECONDS:
        raise gr.Error(
            f"Audio is {duration_seconds:.1f}s. Please use audio up to "
            f"{MAX_AUDIO_SECONDS:.0f}s."
        )

    waveform = waveform.float()
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)

    if sample_rate != TARGET_SAMPLE_RATE:
        waveform = torchaudio.functional.resample(
            waveform,
            orig_freq=sample_rate,
            new_freq=TARGET_SAMPLE_RATE,
        )

    waveform = torch.nan_to_num(waveform.squeeze(0), nan=0.0, posinf=0.0, neginf=0.0)
    return waveform.clamp(-1.0, 1.0), duration_seconds


def _device_label(device: torch.device | None = None) -> str:
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return "GPU" if device.type == "cuda" else "CPU"


def _details_html(
    *,
    duration_seconds: float | None = None,
    inference_seconds: float | None = None,
    device: torch.device | None = None,
    checkpoint_path: str | None = None,
) -> str:
    duration_text = "--"
    if duration_seconds is not None:
        duration_text = f"{duration_seconds:.1f}s"

    time_text = "--"
    if inference_seconds is not None:
        time_text = f"{inference_seconds:.2f}s"

    device_text = _device_label(device)
    device_class = "gpu" if device_text == "GPU" else "cpu"
    checkpoint_name = "checkpoint-3600"
    if checkpoint_path:
        checkpoint_name = Path(checkpoint_path).name or checkpoint_name

    return f"""
    <div class="detail-grid">
      <div class="detail-item">
        <span class="detail-label">Model</span>
        <span class="detail-value" title="{checkpoint_name}">SeamlessM4T v2 FT</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">Task</span>
        <span class="detail-value">Bahnar -&gt; VN</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">Duration / Time</span>
        <span class="detail-value">{duration_text} / {time_text}</span>
      </div>
      <div class="detail-item">
        <span class="detail-label">Device</span>
        <span class="detail-value device-value">
          <span class="device-dot {device_class}"></span>{device_text}
        </span>
      </div>
    </div>
    """


def _status_html(message: str = "") -> str:
    if not message:
        return ""
    return f'<div class="status-line">{message}</div>'


def translate_audio(audio_path: str | None, beam_size: int | float) -> tuple[str, str, str]:
    beam = max(1, min(10, int(beam_size)))
    checkpoint = _checkpoint_path()

    try:
        pipeline = _load_pipeline(checkpoint)
    except Exception as exc:
        raise gr.Error(f"Failed to load model/checkpoint: {exc}") from exc

    waveform, duration_seconds = _prepare_audio(audio_path)
    started_at = time.perf_counter()

    try:
        audio_inputs = pipeline.feature_extractor(
            raw_speech=[waveform],
            padding=True,
            pad_to_multiple_of=8,
            return_tensors="pt",
            sampling_rate=TARGET_SAMPLE_RATE,
            return_attention_mask=True,
            do_normalize_per_mel_bins=True,
        )
        input_features = audio_inputs["input_features"].to(pipeline.device)
        attention_mask = audio_inputs.get("attention_mask")
        if attention_mask is not None:
            attention_mask = attention_mask.to(pipeline.device)

        generation_kwargs: dict[str, Any] = {
            "input_features": input_features,
            "attention_mask": attention_mask,
            "tgt_lang": TARGET_LANG,
            "max_length": 512,
            "num_beams": beam,
            "return_dict_in_generate": True,
        }
        if getattr(pipeline.model, "generation_config", None) is not None:
            generation_kwargs["generation_config"] = pipeline.model.generation_config

        with torch.inference_mode():
            generated = pipeline.model.generate(**generation_kwargs)

        generated_ids = generated.sequences if hasattr(generated, "sequences") else generated
        if generated_ids.dim() == 1:
            generated_ids = generated_ids.unsqueeze(0)

        text = pipeline.processor.decode(
            generated_ids[0].detach().cpu().tolist(),
            skip_special_tokens=True,
        ).strip()
    except torch.cuda.OutOfMemoryError as exc:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        raise gr.Error(
            "CUDA out of memory. Try a shorter audio sample, reduce beam size, "
            "or run with a different CUDA_VISIBLE_DEVICES setting."
        ) from exc
    except RuntimeError as exc:
        if "out of memory" in str(exc).lower() and torch.cuda.is_available():
            torch.cuda.empty_cache()
            raise gr.Error(
                "CUDA out of memory. Try a shorter audio sample, reduce beam size, "
                "or run with a different CUDA_VISIBLE_DEVICES setting."
            ) from exc
        raise

    elapsed = time.perf_counter() - started_at
    details = _details_html(
        duration_seconds=duration_seconds,
        inference_seconds=elapsed,
        device=pipeline.device,
        checkpoint_path=pipeline.checkpoint_path,
    )
    status = _status_html(f"Completed with Beam Search, beam size {beam}.")
    return text or "(No translation generated.)", details, status


def clear_outputs() -> tuple[str, str, str]:
    return "", _details_html(), ""


def _textbox_kwargs(**kwargs: Any) -> dict[str, Any]:
    parameters = inspect.signature(gr.Textbox).parameters
    if "buttons" in parameters:
        kwargs["buttons"] = ["copy"]
    elif "show_copy_button" in parameters:
        kwargs["show_copy_button"] = True
    return kwargs


def _audio_kwargs(**kwargs: Any) -> dict[str, Any]:
    parameters = inspect.signature(gr.Audio).parameters
    if "sources" in parameters:
        kwargs["sources"] = ["upload", "microphone"]
    elif "source" in parameters:
        kwargs["source"] = "upload"
    return kwargs


CUSTOM_CSS = """
:root {
  --surface: #f7f9fb;
  --card: #ffffff;
  --text: #191c1e;
  --muted: #464555;
  --outline: #c7c4d8;
  --card-border: #eceef0;
  --primary: #3525cd;
  --primary-bright: #4f46e5;
  --primary-soft: #e2dfff;
  --shadow: 0 1px 3px 0 rgb(0 0 0 / 0.10), 0 1px 2px -1px rgb(0 0 0 / 0.10);
}

.gradio-container {
  background: var(--surface) !important;
  color: var(--text) !important;
  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif !important;
  max-width: none !important;
}

.contain {
  max-width: none !important;
}

footer:not(.app-footer) {
  display: none !important;
}

.top-app-bar {
  position: sticky;
  top: 0;
  z-index: 50;
  background: var(--surface);
  border-bottom: 1px solid var(--outline);
  box-shadow: 0 1px 2px rgb(15 23 42 / 0.05);
}

.top-app-bar-inner,
.app-shell,
.app-footer-inner {
  width: min(1280px, calc(100vw - 64px));
  margin: 0 auto;
}

.top-app-bar-inner {
  min-height: 64px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
}

.top-app-title {
  margin: 0;
  color: var(--primary);
  font-size: 24px;
  line-height: 32px;
  font-weight: 700;
}

.app-bar-actions {
  display: flex;
  align-items: center;
  gap: 8px;
}

.icon-button {
  width: 40px;
  height: 40px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  border: 0;
  border-radius: 9999px;
  color: var(--muted);
  background: transparent;
  cursor: pointer;
  padding: 0;
}

.icon-button svg {
  width: 22px;
  height: 22px;
  display: block;
  fill: none;
  stroke: currentColor;
  stroke-width: 2.2;
  stroke-linecap: round;
  stroke-linejoin: round;
}

.icon-button:hover {
  background: #e6e8ea;
  color: var(--primary);
}

.icon-button:focus-visible {
  outline: 3px solid rgb(79 70 229 / 0.22);
  outline-offset: 2px;
}

.app-shell {
  padding: 32px 0;
}

.hero-copy {
  margin-bottom: 32px;
}

.hero-copy h2 {
  margin: 0 0 8px;
  color: var(--text);
  font-size: 32px;
  line-height: 40px;
  font-weight: 600;
}

.hero-copy p {
  margin: 0;
  color: var(--muted);
  font-size: 18px;
  line-height: 28px;
}

#main-grid {
  display: grid !important;
  grid-template-columns: minmax(0, 7fr) minmax(320px, 5fr);
  gap: 24px;
  align-items: start;
}

#main-grid > div {
  min-width: 0 !important;
}

.left-stack,
.right-stack {
  gap: 32px !important;
}

.app-card {
  background: var(--card) !important;
  border: 1px solid var(--card-border) !important;
  border-radius: 16px !important;
  box-shadow: var(--shadow) !important;
  padding: 24px !important;
}

.app-card .form,
.app-card .block,
.app-card .block.padded {
  border-color: var(--outline) !important;
  border-radius: 8px !important;
}

.card-heading {
  display: flex;
  align-items: center;
  gap: 8px;
  margin-bottom: 16px;
}

.card-heading h3,
.detail-heading {
  margin: 0;
  color: var(--text);
  font-size: 24px;
  line-height: 32px;
  font-weight: 600;
}

.detail-heading {
  color: var(--muted);
  font-size: 14px;
  line-height: 20px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
}

.heading-icon {
  width: 24px;
  height: 24px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--primary);
  background: var(--primary-soft);
  border-radius: 8px;
  font-size: 14px;
  font-weight: 700;
}

.audio-meta {
  display: flex;
  justify-content: space-between;
  gap: 16px;
  margin-top: 12px;
  color: var(--muted);
  font-size: 12px;
  line-height: 16px;
  font-weight: 600;
}

.settings-grid {
  display: grid;
  grid-template-columns: minmax(0, 1fr) minmax(0, 1fr);
  gap: 24px;
}

.settings-card {
  padding: 44px !important;
}

.settings-card .card-heading {
  gap: 12px;
  margin-bottom: 32px;
}

.settings-card .card-heading h3 {
  color: #111827;
  font-size: 32px;
  line-height: 40px;
  font-weight: 700;
}

.settings-gear {
  width: 32px;
  height: 32px;
  display: inline-flex;
  align-items: center;
  justify-content: center;
  color: var(--primary);
  font-size: 28px;
  line-height: 1;
}

.settings-field {
  gap: 8px !important;
}

.settings-label {
  color: #3f3d56;
  font-size: 16px;
  line-height: 20px;
  font-weight: 700;
  letter-spacing: 0.06em;
  text-transform: uppercase;
}

#decoding-method input {
  min-height: 56px !important;
  border: 1px solid #d9d7e8 !important;
  border-radius: 6px !important;
  background: #f8fafc !important;
  color: #111827 !important;
  font-size: 22px !important;
  line-height: 28px !important;
  box-shadow: none !important;
}

#decoding-method input:disabled {
  opacity: 1 !important;
  -webkit-text-fill-color: #111827 !important;
}

.beam-row {
  align-items: center !important;
  gap: 16px !important;
}

#beam-size-slider {
  min-width: 0 !important;
}

#beam-size-slider input[type="range"] {
  accent-color: var(--primary) !important;
}

#beam-size-slider input[type="number"],
#beam-size-slider button {
  display: none !important;
}

#beam-size-value {
  flex: 0 0 44px !important;
  min-width: 44px !important;
}

#beam-size-value input {
  border: 0 !important;
  background: transparent !important;
  color: var(--primary) !important;
  font-size: 20px !important;
  line-height: 28px !important;
  font-weight: 700 !important;
  text-align: center !important;
  box-shadow: none !important;
  padding: 0 !important;
}

#beam-size-value input:disabled {
  opacity: 1 !important;
  -webkit-text-fill-color: var(--primary) !important;
}

#translate-btn {
  background: var(--primary) !important;
  border: 0 !important;
  border-radius: 16px !important;
  box-shadow: 0 6px 18px rgb(53 37 205 / 0.22) !important;
  color: #ffffff !important;
  min-height: 64px !important;
  font-size: 24px !important;
  line-height: 32px !important;
  font-weight: 600 !important;
}

#translate-btn:hover {
  background: var(--primary-bright) !important;
  box-shadow: 0 10px 26px rgb(53 37 205 / 0.26) !important;
}

#run-again-btn {
  color: var(--primary) !important;
  border: 0 !important;
  box-shadow: none !important;
}

.result-header {
  display: flex;
  justify-content: space-between;
  align-items: center;
  gap: 16px;
  padding-bottom: 16px;
  margin-bottom: 16px;
  border-bottom: 1px solid var(--card-border);
}

.result-title {
  display: flex;
  align-items: center;
  gap: 12px;
}

.language-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  border-radius: 9999px;
  background: var(--primary-soft);
  color: var(--primary);
  padding: 4px 12px;
  font-size: 12px;
  line-height: 16px;
  font-weight: 700;
}

.result-title h3 {
  margin: 0;
  color: var(--text);
  font-size: 24px;
  line-height: 32px;
  font-weight: 600;
}

#translation-output textarea {
  color: var(--text) !important;
  font-size: 18px !important;
  line-height: 28px !important;
  min-height: 220px !important;
}

.detail-grid {
  display: grid;
  grid-template-columns: repeat(2, minmax(0, 1fr));
  gap: 16px 24px;
}

.detail-item {
  min-width: 0;
  display: flex;
  flex-direction: column;
  gap: 2px;
}

.detail-label {
  color: #777587;
  font-size: 12px;
  line-height: 16px;
  font-weight: 600;
}

.detail-value {
  color: var(--text);
  font-size: 16px;
  line-height: 24px;
  overflow: hidden;
  text-overflow: ellipsis;
  white-space: nowrap;
}

.device-value {
  display: inline-flex;
  align-items: center;
  gap: 6px;
}

.device-dot {
  width: 8px;
  height: 8px;
  border-radius: 9999px;
  background: #9ca3af;
}

.device-dot.gpu {
  background: #22c55e;
}

.device-dot.cpu {
  background: #64748b;
}

.status-line {
  margin-top: 12px;
  color: var(--muted);
  font-size: 14px;
  line-height: 20px;
  font-weight: 500;
}

.app-footer {
  display: block !important;
  background: #f2f4f6;
  border-top: 1px solid var(--outline);
  color: var(--muted);
}

.app-footer-inner {
  min-height: 84px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  gap: 24px;
}

.footer-copy {
  font-size: 12px;
  line-height: 16px;
  font-weight: 600;
}

.footer-links {
  display: flex;
  gap: 24px;
  flex-wrap: wrap;
}

.footer-links a {
  color: var(--muted);
  font-size: 14px;
  line-height: 20px;
  font-weight: 500;
  text-decoration: none;
}

.footer-links a:hover {
  color: var(--primary);
}

@media (max-width: 900px) {
  .top-app-bar-inner,
  .app-shell,
  .app-footer-inner {
    width: min(100vw - 32px, 1280px);
  }

  .top-app-title {
    font-size: 18px;
    line-height: 26px;
  }

  .hero-copy h2 {
    font-size: 24px;
    line-height: 32px;
  }

  #main-grid,
  .settings-grid,
  .detail-grid {
    grid-template-columns: 1fr;
  }

  .app-footer-inner {
    align-items: flex-start;
    flex-direction: column;
    justify-content: center;
    padding: 24px 0;
  }
}
"""


APP_BAR_HTML = """
<header class="top-app-bar">
  <div class="top-app-bar-inner">
    <h1 class="top-app-title">Bahnar-Vietnamese Speech Translation</h1>
    <div class="app-bar-actions" aria-label="Demo links">
      <button class="icon-button" type="button" title="NLP Laboratory" aria-label="NLP Laboratory">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <path d="M3 21h18" />
          <path d="M5 21V9" />
          <path d="M9 21V9" />
          <path d="M15 21V9" />
          <path d="M19 21V9" />
          <path d="M2 9h20" />
          <path d="M12 3 3 9h18l-9-6Z" />
        </svg>
      </button>
      <button class="icon-button" type="button" title="Demo information" aria-label="Demo information">
        <svg viewBox="0 0 24 24" aria-hidden="true">
          <circle cx="12" cy="12" r="9" />
          <path d="M12 10v6" />
          <path d="M12 7h.01" />
        </svg>
      </button>
    </div>
  </div>
</header>
"""


HEADER_HTML = """
<section class="hero-copy">
  <h2>Bahnar-Vietnamese Speech Translation Demo</h2>
  <p>Upload or record Bahnar audio to generate Vietnamese translation.</p>
</section>
"""


FOOTER_HTML = """
<footer class="app-footer">
  <div class="app-footer-inner">
    <div class="footer-copy">&copy; 2026 Academic Thesis Demo | NLP Laboratory</div>
    <nav class="footer-links" aria-label="Footer links">
      <a href="#">Institutional Branding</a>
      <a href="#">Research Paper</a>
      <a href="#">Contact</a>
    </nav>
  </div>
</footer>
"""


def _blocks_kwargs() -> dict[str, Any]:
    kwargs: dict[str, Any] = {"title": APP_TITLE, "analytics_enabled": False}
    if "css" in inspect.signature(gr.Blocks).parameters:
        kwargs["css"] = CUSTOM_CSS
    return kwargs


def build_demo() -> gr.Blocks:
    default_beam = _env_int("DEMO_BEAM_SIZE", default=5, minimum=1, maximum=10)

    with gr.Blocks(**_blocks_kwargs()) as demo:
        gr.HTML(APP_BAR_HTML)

        with gr.Column(elem_classes=["app-shell"]):
            gr.HTML(HEADER_HTML)

            with gr.Row(elem_id="main-grid"):
                with gr.Column(scale=7, elem_classes=["left-stack"]):
                    with gr.Group(elem_classes=["app-card"]):
                        gr.HTML(
                            """
                            <div class="card-heading">
                              <span class="heading-icon">A</span>
                              <h3>Input Audio</h3>
                            </div>
                            """
                        )
                        audio_input = gr.Audio(
                            **_audio_kwargs(
                                type="filepath",
                                label="Upload or record Bahnar audio",
                                show_label=True,
                                interactive=True,
                                elem_id="audio-input",
                            )
                        )
                        gr.HTML(
                            """
                            <div class="audio-meta">
                              <span>Supported: WAV, MP3, FLAC</span>
                              <span>Max: 45s</span>
                            </div>
                            """
                        )
                        gr.Examples(
                            examples=TRAIN_AUDIO_EXAMPLES,
                            inputs=[audio_input],
                            label="Examples from train split",
                            cache_examples=False,
                            examples_per_page=4,
                        )

                    with gr.Group(elem_classes=["app-card", "settings-card"]):
                        gr.HTML(
                            """
                            <div class="card-heading">
                              <span class="settings-gear" aria-hidden="true">&#9881;</span>
                              <h3>Translation Settings</h3>
                            </div>
                            """
                        )
                        with gr.Row(elem_classes=["settings-grid"]):
                            with gr.Column(elem_classes=["settings-field"]):
                                gr.HTML('<div class="settings-label">Decoding Method</div>')
                                decoding_method = gr.Textbox(
                                    value="Beam Search",
                                    show_label=False,
                                    interactive=False,
                                    elem_id="decoding-method",
                                    container=False,
                                )
                            with gr.Column(elem_classes=["settings-field"]):
                                gr.HTML('<div class="settings-label">Beam Size (1-10)</div>')
                                with gr.Row(elem_classes=["beam-row"]):
                                    beam_size = gr.Slider(
                                        minimum=1,
                                        maximum=10,
                                        value=default_beam,
                                        step=1,
                                        show_label=False,
                                        interactive=True,
                                        elem_id="beam-size-slider",
                                        container=False,
                                        scale=8,
                                        min_width=180,
                                    )
                                    beam_size_value = gr.Number(
                                        value=default_beam,
                                        show_label=False,
                                        interactive=False,
                                        precision=0,
                                        elem_id="beam-size-value",
                                        container=False,
                                        scale=1,
                                        min_width=44,
                                    )

                    translate_button = gr.Button(
                        "Translate to Vietnamese",
                        variant="primary",
                        elem_id="translate-btn",
                    )

                with gr.Column(scale=5, elem_classes=["right-stack"]):
                    with gr.Group(elem_classes=["app-card"]):
                        gr.HTML(
                            """
                            <div class="result-header">
                              <div class="result-title">
                                <span class="language-chip">Vietnamese</span>
                                <h3>Translation</h3>
                              </div>
                            </div>
                            """
                        )
                        translation_output = gr.Textbox(
                            **_textbox_kwargs(
                                label="Output translation",
                                placeholder="Vietnamese translation will appear here.",
                                lines=8,
                                max_lines=14,
                                interactive=False,
                                elem_id="translation-output",
                            )
                        )
                        status_output = gr.HTML(value="")
                        with gr.Row():
                            run_again_button = gr.Button(
                                "Run again",
                                elem_id="run-again-btn",
                            )

                    with gr.Group(elem_classes=["app-card"]):
                        gr.HTML(
                            """
                            <div class="card-heading">
                              <span class="heading-icon">D</span>
                              <h4 class="detail-heading">Inference Details</h4>
                            </div>
                            """
                        )
                        details_output = gr.HTML(value=_details_html())

        gr.HTML(FOOTER_HTML)

        outputs = [translation_output, details_output, status_output]
        inputs = [audio_input, beam_size]

        translate_button.click(
            fn=translate_audio,
            inputs=inputs,
            outputs=outputs,
            api_name="translate",
            show_progress="full",
        )
        run_again_button.click(
            fn=translate_audio,
            inputs=inputs,
            outputs=outputs,
            api_name="run_again",
            show_progress="full",
        )

        if hasattr(audio_input, "clear"):
            audio_input.clear(
                fn=clear_outputs,
                inputs=None,
                outputs=outputs,
                show_progress="hidden",
            )

        beam_size.change(
            lambda value: int(value),
            inputs=beam_size,
            outputs=beam_size_value,
            show_progress="hidden",
        )

    return demo


def _queue_demo(demo: gr.Blocks) -> gr.Blocks:
    parameters = inspect.signature(demo.queue).parameters
    if "default_concurrency_limit" in parameters:
        return demo.queue(default_concurrency_limit=1)
    if "concurrency_count" in parameters:
        return demo.queue(concurrency_count=1)
    return demo.queue()


def main() -> None:
    logging.basicConfig(level=os.getenv("DEMO_LOG_LEVEL", "INFO"))
    port = _env_int("DEMO_SERVER_PORT", default=7860, minimum=1, maximum=65_535)
    server_name = os.getenv("DEMO_SERVER_NAME", "0.0.0.0")

    demo = build_demo()
    launch_kwargs: dict[str, Any] = {"server_name": server_name, "server_port": port}
    launch_parameters = inspect.signature(demo.launch).parameters
    if "show_error" in launch_parameters:
        launch_kwargs["show_error"] = True
    if "css" in launch_parameters:
        launch_kwargs["css"] = CUSTOM_CSS
    _queue_demo(demo).launch(**launch_kwargs)


if __name__ == "__main__":
    main()
