"""
Dataset and data collator classes for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import random
import logging
from typing import Optional, Dict, List, Any, Callable
from dataclasses import dataclass
import os
import numpy as np
import torch
import soundfile as sf
import pandas as pd
from torch.utils.data import Dataset
from transformers import AutoProcessor
from transformers import SeamlessM4TFeatureExtractor


try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

logger = logging.getLogger(__name__)

    
class ViBaSpeechToTextDataset(Dataset):
    """
    Dataset for training SeamlessM4Tv2ForSpeechToTextTrain_Pivot model.
    
    Args:
        excel_path: Path to Excel file containing data
        audio_col: Column name containing audio file paths or URLs (default: "source")
        vie_col: Column name containing Vietnamese text (default: "Tiếng Việt")
        eng_col: Column name containing English text (default: "Tiếng Anh")
        target_sr: Target sample rate for audio (default: 16000)
        mono: Convert audio to mono if True (default: True)
        augment_fn: Optional audio augmentation function
        use_cache: Enable in-memory caching of processed samples
    """

    def __init__(
        self,
        excel_path: str,
        audio_col: str = "source",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        target_sr: int = 16000,
        mono: bool = True,
        processor: AutoProcessor = None,
        augment_fn: Optional[Callable[[torch.Tensor, int], torch.Tensor]] = None,
        use_cache: bool = False,
        max_audio_length: Optional[int] = None,  # Max audio length in seconds
        max_text_length: Optional[int] = None,  # Max text length in tokens
    ):
        self.df = pd.read_csv(excel_path)

        self.df[audio_col] = (
            self.df[audio_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace("\\", "/", regex=False)
        )
        
        self.processor = processor if processor is not None else AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
        self.audio_col = audio_col
        self.vie_col = vie_col
        self.eng_col = eng_col
        self.target_sr = target_sr
        self.mono = mono
        self.augment_fn = augment_fn
        self.use_cache = use_cache
        self.cache = {} if use_cache else None
        self.prefix_audio_name = os.path.dirname(excel_path)
        self.max_audio_length = max_audio_length
        self.max_text_length = max_text_length
        
        logger.info(f"Loaded dataset with {len(self.df)} samples from {excel_path}")
        
        # Filter out samples with audio too long (if max_audio_length is specified)
        if max_audio_length is not None:
            original_count = len(self.df)
            valid_indices = []
            
            logger.info(f"Filtering samples with audio > {max_audio_length}s...")
            for idx in range(len(self.df)):
                row = self.df.iloc[idx]
                audio_source = str(row[self.audio_col]).strip()
                audio_path = os.path.join(self.prefix_audio_name, audio_source)
                
                try:
                    # Quick check: load audio and check duration
                    waveform, sr = sf.read(audio_path, dtype='float32')
                    duration_seconds = len(waveform) / sr
                    
                    if duration_seconds <= max_audio_length:
                        valid_indices.append(idx)
                    else:
                        logger.debug(f"Skipped {audio_source}: {duration_seconds:.1f}s > {max_audio_length}s")
                except Exception as e:
                    logger.warning(f"Failed to check {audio_source}: {e}, skipping")
            
            # Filter dataframe
            self.df = self.df.iloc[valid_indices].reset_index(drop=True)
            filtered_count = original_count - len(self.df)
            
            logger.info(f"Filtered out {filtered_count} samples (too long or error)")
            logger.info(f"Remaining: {len(self.df)} samples")
        
        if use_cache:
            logger.info("In-memory caching enabled")
        if max_text_length is not None:
            logger.info(f"Max text length: {max_text_length} tokens")
    
    def _load_audio(self, audio_source: str) -> tuple:
        """
        Load audio from local file using soundfile.
        Returns (waveform, sample_rate, duration_seconds)
        """
        try:
            # Load audio using soundfile (returns numpy array and sample rate)
            waveform, sr = sf.read(audio_source, dtype='float32')
            
            # Calculate duration
            duration_seconds = len(waveform) / sr
            
            # Convert to torch tensor
            # soundfile returns shape (samples,) for mono or (samples, channels) for stereo
            if waveform.ndim == 1:
                # Mono: add channel dimension -> (1, samples)
                waveform = torch.from_numpy(waveform).unsqueeze(0)
            else:
                # Stereo/Multi-channel: transpose to (channels, samples)
                waveform = torch.from_numpy(waveform.T)
            
            return waveform, sr, duration_seconds
        except Exception as e:
            logger.error(f"Failed to load audio from {audio_source}: {e}")
            raise

    def _process_audio(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Process audio: convert to mono, resample, apply augmentation"""
        waveform = waveform.float()

        # Convert to mono if needed
        # waveform shape: (channels, samples) or (1, samples) for mono
        if self.mono:
            original_channels = waveform.shape[0]
            if waveform.shape[0] > 1:
                # Multiple channels: average to mono
                logger.debug(f"Converting {original_channels} channels to mono")
                waveform = torch.mean(waveform, dim=0, keepdim=True)
            # Ensure 1D: squeeze channel dimension if present
            if waveform.ndim > 1:
                waveform = waveform.squeeze(0)

        # Resample if needed
        if sr != self.target_sr:
            original_sr = sr
            original_length = waveform.shape[-1]
            logger.debug(f"Resampling audio: {original_sr}Hz -> {self.target_sr}Hz (length: {original_length} -> ~{int(original_length * self.target_sr / original_sr)})")
            
            # Ensure waveform is 1D for resampling
            if waveform.ndim > 1:
                waveform = waveform.squeeze(0)
            
            if LIBROSA_AVAILABLE:
                # Use librosa for resampling (expects 1D numpy array)
                waveform_np = waveform.numpy()
                waveform_resampled = librosa.resample(
                    waveform_np, 
                    orig_sr=sr,
                    target_sr=self.target_sr,
                    res_type='kaiser_best'
                )
                waveform = torch.from_numpy(waveform_resampled)
                logger.debug(f"Resampled using librosa: {len(waveform_np)} -> {len(waveform_resampled)} samples")
            else:
                # Fallback to simple linear interpolation
                logger.warning("librosa not available, using simple resampling")
                ratio = self.target_sr / sr
                new_length = int(waveform.shape[-1] * ratio)
                # interpolate expects (batch, channels, length)
                waveform = torch.nn.functional.interpolate(
                    waveform.unsqueeze(0).unsqueeze(0),
                    size=new_length,
                    mode='linear',
                    align_corners=False
                ).squeeze(0).squeeze(0)
                logger.debug(f"Resampled using torch interpolate: {original_length} -> {new_length} samples")
            sr = self.target_sr

        # Apply augmentation if provided
        if self.augment_fn is not None:
            waveform = self.augment_fn(waveform, sr)
        
        return waveform
    
    def _tokenize_text(self, text: str, language: str) -> tuple:
        """Tokenize text and return token IDs and attention mask"""
        if not text:
            return None, None
        
        # Use max_text_length if specified, otherwise default to 4096
        max_len = self.max_text_length if self.max_text_length is not None else 4096
        
        encoded = self.processor(
            text=text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_len,
            src_lang=language,
        )
        tokens = encoded["input_ids"].squeeze(0)  # Shape: [seq_len]
        attention_mask = encoded["attention_mask"].squeeze(0)  # Shape: [seq_len]
        
        return tokens, attention_mask

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Check cache first
        if self.use_cache and idx in self.cache:
            return self.cache[idx]
        
        row = self.df.iloc[idx]
        
        # Get audio source
        audio_source = str(row[self.audio_col]).strip()
        audio_source = os.path.join(self.prefix_audio_name, audio_source)
        
        # Get text data
        vie_text = str(row[self.vie_col]) if not pd.isna(row[self.vie_col]) else ""
        eng_text = str(row[self.eng_col]) if (self.eng_col in self.df.columns and not pd.isna(row[self.eng_col])) else None

        # Load and process audio
        waveform, sr, duration_seconds = self._load_audio(audio_source)
        waveform = self._process_audio(waveform, sr)

        # Tokenize texts
        vie_tokens, vie_attention_mask = self._tokenize_text(vie_text, "vie")
        eng_tokens, eng_attention_mask = self._tokenize_text(eng_text, "eng")

        result = {
            "waveform": waveform,
            "raw_vie": vie_text,
            "raw_eng": eng_text,
            "vie_input_ids": vie_tokens,
            "vie_attention_mask": vie_attention_mask,
            "eng_input_ids": eng_tokens,
            "eng_attention_mask": eng_attention_mask,
            "source": audio_source,
            "audio_duration_seconds": duration_seconds,  # Add audio duration for logging
        }
        
        # Cache result if enabled
        if self.use_cache:
            self.cache[idx] = result
        
        return result


@dataclass
class DataCollatorSpeechToText:
    """
    Data collator that will dynamically pad the inputs received and process audio features.
    
    Args:
        feature_extractor: SeamlessM4TFeatureExtractor for audio processing
        processor: AutoProcessor for text tokenization (used for padding)
        padding: Padding strategy for text (default: True for dynamic padding)
        pad_to_multiple_of: Pad to a multiple of this value for efficiency
        target_language: Which language to use as target/labels ("vi" or "en", default: "vi")
        pivot_language: Which language to use as pivot/context ("vi" or "en", default: "en")
        ignore_index: Value to use for padding in labels (default: -100)
    """
    
    feature_extractor: SeamlessM4TFeatureExtractor
    processor: AutoProcessor
    padding: bool = True
    pad_to_multiple_of: Optional[int] = 8
    target_language: str = "vie"  # Vietnamese as target
    pivot_language: str = "eng"   # English as pivot/context
    ignore_index: int = -100
    
    def _extract_audio_features(self, waveforms: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Extract and pad audio features"""
        return self.feature_extractor(
            raw_speech=waveforms,
            padding=self.padding,
            pad_to_multiple_of=self.pad_to_multiple_of,
            return_tensors="pt",
            sampling_rate=16000,
            return_attention_mask=True,
            do_normalize_per_mel_bins=True,
        )
    
    def _pad_tokens(self, token_ids_list: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Pad token sequences"""
        return self.processor.tokenizer.pad(
            {"input_ids": token_ids_list},
            padding=self.padding,
            return_tensors="pt",
            pad_to_multiple_of=self.pad_to_multiple_of,
        )
    
    def _prepare_labels(self, token_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Prepare labels by replacing padding tokens with ignore_index"""
        mask = attention_mask.eq(1)
        return torch.where(mask, token_ids, torch.tensor(self.ignore_index))
    
    def _get_language_tokens(self, features: List[Dict[str, Any]], language: str) -> List[torch.Tensor]:
        """Extract token IDs for specified language"""
        col_name = f"{language}_input_ids"
        return [f[col_name] for f in features if f[col_name] is not None]
    
    def __call__(self, features: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """
        Process a batch of samples: extract audio features and pad text tokens.
        
        Args:
            features: List of samples from ViBaSpeechToTextDataset
            
        Returns:
            Dictionary containing batched and padded features ready for model input
        """
        # Extract waveforms for audio feature extraction
        waveforms = [f["waveform"] for f in features]
        
        # Log audio durations in this batch
        if "audio_duration_seconds" in features[0]:
            durations = [f["audio_duration_seconds"] for f in features]
            min_dur = min(durations)
            max_dur = max(durations)
            avg_dur = sum(durations) / len(durations)
            logger.debug(f"Batch audio durations: min={min_dur:.1f}s, max={max_dur:.1f}s, avg={avg_dur:.1f}s")
        
        # Process audio features using SeamlessM4TFeatureExtractor
        audio_features = self._extract_audio_features(waveforms)
        
        batch = {
            "audio_input_features": audio_features["input_features"],
            "audio_attention_mask": audio_features["attention_mask"],
        }
        
        # Process target language tokens (labels)
        target_ids = self._get_language_tokens(features, self.target_language)
        
        if target_ids:
            labels_batch = self._pad_tokens(target_ids)
            labels = self._prepare_labels(labels_batch["input_ids"], labels_batch["attention_mask"])
            batch["labels"] = labels
            # Keep raw target token IDs and masks for debugging/analysis
            batch["labels_input_ids"] = labels_batch["input_ids"]
            batch["labels_attention_mask"] = labels_batch["attention_mask"]
        
        # Process pivot language tokens (for context/conditioning)
        pivot_ids = self._get_language_tokens(features, self.pivot_language)
        
        if pivot_ids:
            pivot_batch = self._pad_tokens(pivot_ids)
            batch["text_input_pivot_ids"] = pivot_batch["input_ids"]
            batch["text_pivot_attention_mask"] = pivot_batch["attention_mask"]
        
        # Add raw text for evaluation (reference text)
        batch["raw_vie"] = [f.get("raw_vie", "") for f in features]
        batch["raw_eng"] = [f.get("raw_eng", "") for f in features]
        
        # Add audio durations for logging/debugging
        if "audio_duration_seconds" in features[0]:
            batch["audio_durations"] = [f["audio_duration_seconds"] for f in features]
        
        return batch

