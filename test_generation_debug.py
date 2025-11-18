#!/usr/bin/env python3
"""
Debug script to test generation separately
"""

import sys
import torch
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor
import soundfile as sf

from configs import TrainingConfig
from model_utils import create_model

print("="*70, flush=True)
print("GENERATION DEBUG TEST", flush=True)
print("="*70, flush=True)

# Load config
config = TrainingConfig()
config.cpu_offload = False  # Important!
config.use_fsdp = False  # Test without FSDP first

print("\n[1] Creating model...", flush=True)
model, model_config = create_model(config)
model = model.cuda()
model.eval()
print("✓ Model loaded and on CUDA", flush=True)

# Load processor
print("\n[2] Loading processor...", flush=True)
processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
feature_extractor = SeamlessM4TFeatureExtractor(
    feature_size=80,
    sampling_rate=16000,
    num_mel_bins=80,
    padding_value=0.0,
    stride=2,
)
print("✓ Processor loaded", flush=True)

# Load test audio
print("\n[3] Loading test audio...", flush=True)
audio_file = "Test_S2T_Bahnar/oneway_251021_1.wav"
waveform, sr = sf.read(audio_file, dtype='float32')
print(f"✓ Audio loaded: shape={waveform.shape}, sr={sr}", flush=True)

# Convert to tensor
if waveform.ndim == 1:
    waveform = torch.from_numpy(waveform).unsqueeze(0)
else:
    waveform = torch.from_numpy(waveform.T)

print(f"  Waveform tensor shape: {waveform.shape}", flush=True)

# Extract features
print("\n[4] Extracting features...", flush=True)
audio_features = feature_extractor(
    raw_speech=[waveform],
    return_tensors="pt",
    sampling_rate=16000,
)
audio_input = audio_features["input_features"].cuda()
print(f"✓ Features extracted: shape={audio_input.shape}", flush=True)

# Test encoder
print("\n[5] Testing encoder...", flush=True)
with torch.no_grad():
    try:
        encoder_outputs = model.speech_encoder(
            input_features=audio_input,
            output_attentions=False,
            output_hidden_states=False,
        )
        encoder_hidden_states = encoder_outputs[0]
        print(f"✓ Encoder succeeded: output shape={encoder_hidden_states.shape}", flush=True)
    except Exception as e:
        print(f"✗ Encoder failed: {e}", flush=True)
        sys.exit(1)

# Test decoder with simple input
print("\n[6] Testing decoder...", flush=True)
decoder_start_token_id = 3
lang_token_id = 256094

input_ids = torch.tensor([[decoder_start_token_id, lang_token_id]], device="cuda")
print(f"  input_ids shape: {input_ids.shape}, dtype: {input_ids.dtype}", flush=True)
print(f"  encoder_hidden_states shape: {encoder_hidden_states.shape}", flush=True)

with torch.no_grad():
    try:
        decoder_outputs = model.text_decoder(
            input_ids=input_ids,
            encoder_hidden_states=encoder_hidden_states,
            encoder_attention_mask=None,
            use_cache=False,
        )
        print(f"✓ Decoder succeeded", flush=True)
        
        if isinstance(decoder_outputs, tuple):
            logits = decoder_outputs[0]
        else:
            logits = decoder_outputs
        
        print(f"  Decoder output logits shape: {logits.shape}", flush=True)
        
    except Exception as e:
        print(f"✗ Decoder failed: {e}", flush=True)
        import traceback
        traceback.print_exc()
        sys.exit(1)

print("\n" + "="*70, flush=True)
print("ALL TESTS PASSED!", flush=True)
print("="*70, flush=True)

