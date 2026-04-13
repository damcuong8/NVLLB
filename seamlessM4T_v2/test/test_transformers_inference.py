"""
Simple inference script using transformers library for SeamlessM4Tv2ForSpeechToText
"""
import torch
from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText
from transformers import AutoProcessor
import soundfile as sf
import sys
import librosa
import numpy as np
def inference_speech_to_text(audio_path, model_name="facebook/seamless-m4t-v2-large", target_lang="vie"):
    """
    Perform speech-to-text inference using transformers library
    
    Args:
        audio_path: Path to audio file
        model_name: HuggingFace model name
        target_lang: Target language code (e.g., "vie" for Vietnamese)
    """
    # Load model and processor
    print(f"Loading model: {model_name}")
    model = SeamlessM4Tv2ForSpeechToText.from_pretrained(model_name, cache_dir="hf_models/X-Text-seamless-m4t-v2-large/")
    processor = AutoProcessor.from_pretrained(model_name)
    
    # Move model to device
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.eval()
    
    print(f"Using device: {device}")
    
    # Load audio file
    print(f"Loading audio from: {audio_path}")
    audio, sampling_rate = sf.read(audio_path)
    
    # Convert to mono if stereo
    if len(audio.shape) > 1 and audio.shape[1] > 1:
        print(f"Converting stereo to mono (shape: {audio.shape})")
        audio = np.mean(audio, axis=1)
    
    # Resample to 16kHz if needed
    target_sr = 16000
    if sampling_rate != target_sr:
        print(f"Resampling from {sampling_rate}Hz to {target_sr}Hz")
        audio = librosa.resample(audio, orig_sr=sampling_rate, target_sr=target_sr)
        sampling_rate = target_sr
    
    print(f"Audio shape: {audio.shape}, Sampling rate: {sampling_rate}Hz")
    
    # Process audio
    inputs = processor(
        audio=audio,
        return_tensors="pt",
    )
    
    # Move inputs to device
    inputs = {k: v.to(device) for k, v in inputs.items()}
    
    # Inference
    print("Running inference...")
    with torch.no_grad():
        output = model.generate(**inputs, tgt_lang=target_lang)
    
    # Decode output
    text = processor.decode(output[0].tolist(), skip_special_tokens=True)
    
    print(f"Transcribed text: {text}")
    return text


if __name__ == "__main__":

    audio_path = "Test_S2T_Bahnar/test_eng/audiotest2.wav"
    target_lang = "vie"
    
    result = inference_speech_to_text(audio_path, target_lang=target_lang)
    print(f"\nFinal result: {result}")

