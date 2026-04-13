from dataclasses import dataclass

import torch
from transformers import TextStreamer
from unsloth import FastModel
from dataset import DEFAULT_SYSTEM_PROMPT


@dataclass
class ModelLoadConfig:
    model_name: str = "unsloth/gemma-4-E2B-it"
    dtype: str | None = None
    max_seq_length: int = 8192
    load_in_4bit: bool = False
    full_finetuning: bool = False
    token: str | None = None


def load_base_model(config: ModelLoadConfig):
    """Load Gemma4 model + processor through Unsloth."""
    model, processor = FastModel.from_pretrained(
        model_name=config.model_name,
        dtype=config.dtype,
        max_seq_length=config.max_seq_length,
        load_in_4bit=config.load_in_4bit,
        full_finetuning=config.full_finetuning,
        token=config.token,
    )
    return model, processor


def build_s2t_messages(audio_array, transcript: str | None = None):
    """Build chat-template messages for speech-to-text."""
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": DEFAULT_SYSTEM_PROMPT}],
        },
        {
            "role": "user",
            "content": [
                {"type": "audio", "audio": audio_array},
                {"type": "text", "text": "Please translate this audio from Bahnar to Vietnamese text."},
            ],
        },
    ]
    if transcript is not None:
        messages.append(
            {
                "role": "assistant",
                "content": [{"type": "text", "text": str(transcript)}],
            }
        )
    return messages


@torch.inference_mode()
def do_inference(model, processor, messages, max_new_tokens: int = 128):
    """Run Gemma4 inference with chat template."""
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    ).to(model.device)

    return model.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        streamer=TextStreamer(processor, skip_prompt=True),
    )