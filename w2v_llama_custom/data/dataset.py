"""Dataset for loading audio and text from CSV files using pandas."""

import os
import torch
import torchaudio
import logging
import pandas as pd
from pathlib import Path
from typing import Dict, Any, Optional
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)


class S2TTDataset(Dataset):
    """Dataset that reads from CSV files using pandas.
    
    CSV format (configurable column names):
    - audio_col: Path to audio file (relative or absolute)
    - target_text_col: Target text (Vietnamese translation)
    - source_text_col: Source text (Bahnar, optional)
    
    Features:
    - Pandas-based CSV loading
    - Configurable column names
    - Audio prefix path support
    - Length filtering
    - Audio normalization
    - Caching (optional)
    """
    
    def __init__(
        self,
        csv_path: str,
        tokenizer,
        # Column names
        audio_col: str = "Audio_path",
        target_text_col: str = "Tiếng Việt",
        source_text_col: str = "Tiếng BaNa",
        # Audio processing
        sample_rate: int = 16000,
        normalize_audio: bool = True,
        min_audio_len: int = 16000,       # 1 second
        max_audio_len: int = 800000,      # 50 seconds
        max_audio_seconds: Optional[float] = None,  # Filter by duration
        # Optional
        audio_prefix: Optional[str] = None,  # Prefix path for audio files
        use_cache: bool = False,
    ):
        self.csv_path = Path(csv_path)
        self.tokenizer = tokenizer
        
        # Column names
        self.audio_col = audio_col
        self.target_text_col = target_text_col
        self.source_text_col = source_text_col
        
        # Audio processing
        self.sample_rate = sample_rate
        self.normalize_audio = normalize_audio
        self.min_audio_len = min_audio_len
        self.max_audio_len = max_audio_len
        
        # Audio prefix (fallback to CSV directory if not specified)
        self.audio_prefix = audio_prefix if audio_prefix else str(self.csv_path.parent)
        
        # Cache
        self.use_cache = use_cache
        self.cache = {} if use_cache else None
        
        # Resampler cache (lazy init per source sample rate)
        self._resamplers: Dict[int, torchaudio.transforms.Resample] = {}
        
        # Load CSV
        self.df = self._load_csv()
        logger.info(f"Loaded {len(self.df)} samples from {csv_path}")
        
        # Filter by audio duration if specified
        if max_audio_seconds is not None:
            self._filter_by_duration(max_audio_seconds)
    
    def _load_csv(self) -> pd.DataFrame:
        """Load CSV file into DataFrame."""
        df = pd.read_csv(self.csv_path)
        
        # Clean audio paths
        df[self.audio_col] = (
            df[self.audio_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace("\\", "/", regex=False)
        )
        
        # Drop rows with empty audio paths
        df = df[df[self.audio_col] != ""].reset_index(drop=True)
        
        return df
    
    def _filter_by_duration(self, max_seconds: float):
        """Filter samples by audio duration using torchaudio.info."""
        logger.info(f"Filtering samples with audio > {max_seconds}s...")
        original_count = len(self.df)
        valid_indices = []
        
        for idx in range(len(self.df)):
            audio_path = self._get_audio_path(idx)
            info = torchaudio.info(audio_path)
            duration = info.num_frames / info.sample_rate
            if duration <= max_seconds:
                valid_indices.append(idx)
            else:
                logger.debug(f"Skipped: {audio_path} ({duration:.1f}s > {max_seconds}s)")
        
        self.df = self.df.iloc[valid_indices].reset_index(drop=True)
        filtered_count = original_count - len(self.df)
        logger.info(f"Filtered out {filtered_count} samples. Remaining: {len(self.df)}")
    
    def _get_audio_path(self, idx: int) -> str:
        """Get full audio path for sample."""
        audio_source = str(self.df.iloc[idx][self.audio_col]).strip()
        
        # If already absolute path, use as-is
        if os.path.isabs(audio_source):
            return audio_source
        
        # Otherwise, prepend audio_prefix
        return os.path.join(self.audio_prefix, audio_source)
    
    def _get_resampler(self, orig_sr: int) -> torchaudio.transforms.Resample:
        """Get or create resampler for given source sample rate."""
        if orig_sr not in self._resamplers:
            self._resamplers[orig_sr] = torchaudio.transforms.Resample(
                orig_freq=orig_sr,
                new_freq=self.sample_rate,
            )
        return self._resamplers[orig_sr]
    
    def _load_audio(self, audio_path: str) -> tuple:
        """Load audio file using torchaudio.
        
        Returns:
            (waveform_tensor, sample_rate)
        """
        waveform, sr = torchaudio.load(audio_path)
        
        # waveform: (channels, time)
        # Convert to mono if multi-channel
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        
        # Squeeze to (time,)
        waveform = waveform.squeeze(0)
        
        return waveform, sr
    
    def _process_audio(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Process audio: resample, normalize."""
        waveform = waveform.float()
        
        # Resample if needed
        if sr != self.sample_rate:
            resampler = self._get_resampler(sr)
            # Resampler expects (channels, time), so unsqueeze and squeeze
            waveform = resampler(waveform.unsqueeze(0)).squeeze(0)
        
        # Normalize
        if self.normalize_audio:
            waveform = waveform / (waveform.abs().max() + 1e-8)
        
        return waveform
    
    def __len__(self) -> int:
        return len(self.df)
    
    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Get a single sample.
        
        Returns:
            dict with keys:
                - audio: torch.Tensor (num_samples,)
                - audio_len: int
                - target_ids: torch.Tensor (seq_len,)
                - target_len: int
                - target_text: str
                - source_text: str
                - audio_path: str
        """
        # Check cache
        if self.use_cache and idx in self.cache:
            return self.cache[idx]
        
        row = self.df.iloc[idx]
        
        # Get audio path and load
        audio_path = self._get_audio_path(idx)
        waveform, sr = self._load_audio(audio_path)
        waveform = self._process_audio(waveform, sr)
        audio_len = len(waveform)
        
        # Filter by length (return dummy if out of range)
        if audio_len < self.min_audio_len or audio_len > self.max_audio_len:
            waveform = torch.zeros(self.min_audio_len)
            audio_len = self.min_audio_len
        
        # Get text fields
        target_text = str(row[self.target_text_col]) if not pd.isna(row[self.target_text_col]) else ""
        source_text = str(row[self.source_text_col]) if self.source_text_col in self.df.columns and not pd.isna(row[self.source_text_col]) else ""
        
        # Tokenize target text
        text_encoder = self.tokenizer.create_encoder()
        target_ids = text_encoder(target_text)
        
        result = {
            'audio': waveform,  # (num_samples,)
            'audio_len': audio_len,
            'target_ids': target_ids,
            'target_len': len(target_ids),
            'target_text': target_text,
            'source_text': source_text,
            'audio_path': audio_path,
        }
        
        # Cache
        if self.use_cache:
            self.cache[idx] = result
        
        return result
