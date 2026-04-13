"""
Test script to translate audio directly without using dataset class
"""
import torch
from transformers import AutoProcessor
import soundfile as sf
import librosa
import numpy as np

from configs import TrainingConfig
from model_utils import load_pretrained_model


def test_audio_translation(audio_path: str, target_lang: str = "vie"):
    """
    Load audio file and translate to target language
    """
    # Load model using load_pretrained_model (like test_evaluation.py)
    config = TrainingConfig()
    model, model_config, _ = load_pretrained_model(config)
    
    # Load processor
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    
    # Move to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    print(f"Model loaded on: {device}")
    print(f"Target language: {target_lang}")
    
    # Load audio
    audio_np, sr = sf.read(audio_path, dtype='float32')
    
    # Convert to mono if stereo
    if len(audio_np.shape) > 1 and audio_np.shape[1] > 1:
        audio_np = np.mean(audio_np, axis=1)
    
    # Resample to 16kHz if needed
    if sr != 16000:
        audio_np = librosa.resample(audio_np, orig_sr=sr, target_sr=16000)
    
    # Convert to torch tensor
    audio_tensor = torch.from_numpy(audio_np).float()
    if audio_tensor.dim() == 1:
        audio_tensor = audio_tensor.unsqueeze(0)  # (1, T)
    
    # Process audio
    audio_inputs = processor(audios=audio_tensor, return_tensors="pt")
    audio_inputs = {k: v.to(device) for k, v in audio_inputs.items()}
    
    # Generate translation
    with torch.no_grad():
        output = model.generate(**audio_inputs, tgt_lang=target_lang, num_beams=5)
    
    # Decode result
    if hasattr(output, 'sequences'):
        generated_ids = output.sequences
    else:
        generated_ids = output
    
    translated_text = processor.decode(generated_ids[0], skip_special_tokens=True)
    
    print(f"\nTranslated text: {translated_text}")
    return translated_text


if __name__ == "__main__":
    import sys
    
    audio_path = sys.argv[1] if len(sys.argv) > 1 else "Test_S2T_Bahnar/test_eng/audiotest2.wav"
    target_lang = sys.argv[2] if len(sys.argv) > 2 else "vie"
    
    test_audio_translation(audio_path, target_lang)
