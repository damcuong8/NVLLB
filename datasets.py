import random
import logging
from typing import Optional, Dict, List, Any, Callable, Union
from dataclasses import dataclass
import os
import numpy as np
import torch
import pandas as pd
from torch.utils.data import Dataset
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from configs import TrainingConfig

import torchaudio
import soundfile as sf

try:
    from audiomentations import Compose, AddBackgroundNoise, ApplyImpulseResponse, PitchShift, OneOf
    AUDIOMENTATIONS_AVAILABLE = True
except ImportError:
    AUDIOMENTATIONS_AVAILABLE = False

try:
    import librosa
    LIBROSA_AVAILABLE = True
except ImportError:
    LIBROSA_AVAILABLE = False

logger = logging.getLogger(__name__)

class ViBaSpeechToTextDataset(Dataset):
    """
    Dataset for training SeamlessM4Tv2ForSpeechToTextTrain_Pivot model with Audiomentations.

    Args:
        excel_path: Path (or list of paths) to CSV/Excel file(s) containing data.
                    Audio paths in each file are resolved relative to its own directory.
        audio_col: Column name containing audio file paths or URLs
        vie_col: Column name containing Vietnamese text
        eng_col: Column name containing English text
        target_sr: Target sample rate for audio (default: 16000)
        mono: Convert audio to mono if True (default: True)
        processor: AutoProcessor instance (transformers)
        use_cache: Enable in-memory caching of processed samples
        max_audio_length: Max audio length in seconds
        max_text_length: Max text length in tokens
        
        -- Audiomentations options --
        use_augmentation: Enable/Disable augmentation
        noise_dir: Path to folder containing noise files (files .wav)
        rir_dir: Path to folder containing RIR files (files .wav)
        aug_noise_prob: Probability of applying background noise
        aug_rir_prob: Probability of applying RIR
        aug_pitch_prob: Probability of applying Pitch Shift
    """

    def __init__(
        self,
        excel_path: Union[str, List[str]],
        audio_col: str = "source",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        target_sr: int = 16000,
        mono: bool = True,
        processor: AutoProcessor = None,
        use_cache: bool = False,
        max_audio_length: Optional[int] = None,  # Max audio length in seconds
        max_text_length: Optional[int] = None,  # Max text length in tokens
        use_augmentation: bool = False,
        noise_dir: Optional[str] = "data_aug/musan",
        rir_dir: Optional[str] = "data_aug/rir_noises",
        aug_noise_prob: float = 0.6,
        aug_rir_prob: float = 0.5,
        aug_pitch_prob: float = 0.5,
    ):
        paths = [excel_path] if isinstance(excel_path, str) else list(excel_path)

        dfs = []
        for path in paths:
            df = pd.read_csv(path)
            df["_prefix_dir"] = os.path.dirname(os.path.abspath(path))
            dfs.append(df)
            logger.info(f"Loaded {len(df)} samples from {path}")

        self.df = pd.concat(dfs, ignore_index=True)

        self.df[audio_col] = (
            self.df[audio_col]
            .fillna("")
            .astype(str)
            .str.strip()
            .str.replace("\\", "/", regex=False)
        )

        self.processor = processor if processor is not None else AutoProcessor.from_pretrained(
            "facebook/seamless-m4t-v2-large"
        )
        self.audio_col = audio_col
        self.vie_col = vie_col
        self.eng_col = eng_col
        self.target_sr = target_sr
        self.mono = mono
        self.use_cache = use_cache
        self.cache = {} if use_cache else None
        self.max_audio_length = max_audio_length
        self.max_text_length = max_text_length

        logger.info(f"Total dataset: {len(self.df)} samples from {len(paths)} file(s)")

        # Filter out samples with audio too long
        if max_audio_length is not None:
            self._filter_long_audio(max_audio_length)

        if use_cache:
            logger.info("In-memory caching enabled")
        if max_text_length is not None:
            logger.info(f"Max text length: {max_text_length} tokens")

        self.use_augmentation = use_augmentation
        self.augment_pipeline = None

        if self.use_augmentation:
            if not AUDIOMENTATIONS_AVAILABLE:
                logger.warning("Audiomentations not installed. Augmentation will be disabled. Run `pip install audiomentations`.")
            else:
                transforms = []

                # 1. Pitch Shift (Không cần folder)
                transforms.append(
                    PitchShift(
                        min_semitones=-2,
                        max_semitones=2,
                        p=aug_pitch_prob
                    )
                )
                logger.info("Augmentation: Added PitchShift")
                
                # 2. Background Noise (Yêu cầu noise_dir)
                if noise_dir and os.path.exists(noise_dir):
                    transforms.append(
                        AddBackgroundNoise(
                            sounds_path=noise_dir,
                            min_snr_db=7.0,
                            max_snr_db=25.0,
                            p=aug_noise_prob
                        )
                    )
                    logger.info(f"Augmentation: Added BackgroundNoise from {noise_dir}")
                elif noise_dir:
                    logger.warning(f"Augmentation: noise_dir '{noise_dir}' not found. Skipping Noise.")

                # 3. RIR / Reverb (Yêu cầu rir_dir)
                if rir_dir and os.path.exists(rir_dir):
                    transforms.append(
                        ApplyImpulseResponse(
                            ir_path=rir_dir,
                            p=aug_rir_prob,
                            leave_length_unchanged=True # Quan trọng để giữ độ dài audio
                        )
                    )
                    logger.info(f"Augmentation: Added RIR from {rir_dir}")
                elif rir_dir:
                    logger.warning(f"Augmentation: rir_dir '{rir_dir}' not found. Skipping RIR.")

                if transforms:
                    self.augment_pipeline = Compose(transforms)
                else:
                    logger.warning("Augmentation enabled but no valid transforms added (check your folder paths).")

    def _resolve_audio_path(self, prefix_dir: str, audio_source: str) -> str:
        """
        Resolve audio path from CSV.

        - If `audio_source` is absolute: normalize and return.
        - If relative: resolve relative to `prefix_dir` (CSV directory), normalize.
        """
        audio_source = str(audio_source).strip()
        if not audio_source:
            return audio_source

        if os.path.isabs(audio_source):
            return os.path.normpath(audio_source)

        rel = audio_source
        if rel.startswith("./"):
            rel = rel[2:]

        # Resolve relative to CSV directory.
        candidate = os.path.normpath(os.path.join(prefix_dir, rel))
        if os.path.exists(candidate):
            return candidate

        # Some manifests contain paths with too many leading "../" segments.
        # Deterministically strip them until the file exists (or we give up).
        tries = 0
        while rel.startswith("../") and tries < 6:
            rel = rel[3:]
            candidate2 = os.path.normpath(os.path.join(prefix_dir, rel))
            if os.path.exists(candidate2):
                return candidate2
            tries += 1

        return candidate

    def _filter_long_audio(self, max_audio_length):
        """Helper to filter dataframe based on audio length"""
        original_count = len(self.df)
        valid_indices = []
        missing_files = 0
        logger.info(f"Filtering samples with audio > {max_audio_length}s...")
        
        for idx in range(len(self.df)):
            row = self.df.iloc[idx]
            audio_source = str(row[self.audio_col]).strip()
            audio_path = self._resolve_audio_path(row["_prefix_dir"], audio_source)
            if not os.path.exists(audio_path):
                missing_files += 1
                continue

            # Use sf.info for faster duration check without loading whole file
            info = sf.info(audio_path)
            duration_seconds = info.duration

            if duration_seconds <= max_audio_length:
                valid_indices.append(idx)
            else:
                logger.debug(
                    f"Skipped {audio_source}: {duration_seconds:.1f}s > {max_audio_length}s"
                )

        self.df = self.df.iloc[valid_indices].reset_index(drop=True)
        filtered_count = original_count - len(self.df)
        logger.info(
            f"Filtered out {filtered_count} samples. Remaining: {len(self.df)} (missing_files={missing_files})"
        )

    def _load_audio(self, audio_source: str) -> tuple:
        """
        Load audio from local file using soundfile.
        Returns (waveform_tensor, sample_rate, duration_seconds)
        """
        waveform_np, sr = sf.read(audio_source, dtype="float32", always_2d=False)
        # soundfile returns shape (T,) for mono or (T, C) for multi-channel
        if waveform_np.ndim == 1:
            # (T,) -> (1, T)
            waveform = torch.from_numpy(waveform_np).unsqueeze(0)
        else:
            # (T, C) -> (C, T)
            waveform = torch.from_numpy(waveform_np.T)

        duration_seconds = float(waveform_np.shape[0]) / float(sr)
        return waveform, int(sr), duration_seconds

    def _process_audio(self, waveform: torch.Tensor, sr: int) -> torch.Tensor:
        """Process audio: convert to mono, resample, apply augmentation"""
        waveform = waveform.float()

        # 1. Convert to mono first
        if self.mono and waveform.shape[0] > 1:
            waveform = torch.mean(waveform, dim=0, keepdim=True)
            
        # 2. Resample logic
        if sr != self.target_sr:
            # (Giữ nguyên logic resample cũ của bạn để đảm bảo tương thích)
            if waveform.ndim > 1:
                waveform_squeeze = waveform.squeeze(0)
            else:
                waveform_squeeze = waveform

            if LIBROSA_AVAILABLE:
                waveform_np = waveform_squeeze.numpy()
                waveform_resampled = librosa.resample(
                    waveform_np,
                    orig_sr=sr,
                    target_sr=self.target_sr,
                    res_type='kaiser_best'
                )
                waveform = torch.from_numpy(waveform_resampled)
            else:
                # Fallback torch interpolate
                ratio = self.target_sr / sr
                new_length = int(waveform.shape[-1] * ratio)
                waveform = torch.nn.functional.interpolate(
                    waveform.unsqueeze(0).unsqueeze(0),
                    size=new_length,
                    mode='linear',
                    align_corners=False
                ).squeeze(0).squeeze(0)
            
            sr = self.target_sr

        # 3. Đảm bảo shape chuẩn trước khi augment (Audiomentations thích 1D cho mono)
        # Waveform lúc này có thể là (1, T) hoặc (T,)
        if waveform.ndim == 2 and waveform.shape[0] == 1:
             waveform = waveform.squeeze(0) # Về (T,)

        # --- THAY ĐỔI: Áp dụng Audiomentations ---
        if self.use_augmentation and self.augment_pipeline is not None:
            try:
                # Audiomentations yêu cầu numpy array
                wav_np = waveform.numpy()
                
                # Apply pipeline
                # sample_rate là bắt buộc cho PitchShift
                augmented_wav_np = self.augment_pipeline(samples=wav_np, sample_rate=sr)
                
                # Convert back to Tensor
                waveform = torch.from_numpy(augmented_wav_np)
            except Exception as e:
                logger.warning(f"Audiomentations failed: {e}. Using original waveform.")

        # Đảm bảo đầu ra luôn là (T,) hoặc (1, T) tùy vào model yêu cầu
        # SeamlessM4T thường chấp nhận input (T,) trong feature extractor
        return waveform

    def _tokenize_text(self, text: str, language: str) -> tuple:
        """Tokenize text and return token IDs and attention mask"""
        if not text:
            return None, None
        
        max_len = self.max_text_length if self.max_text_length is not None else 4096

        encoded = self.processor(
            text=text,
            return_tensors="pt",
            padding=False,
            truncation=True,
            max_length=max_len,
            src_lang=language,
        )
        tokens = encoded["input_ids"].squeeze(0)
        attention_mask = encoded["attention_mask"].squeeze(0)

        return tokens, attention_mask

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        if self.use_cache and idx in self.cache:
            return self.cache[idx]

        row = self.df.iloc[idx]
        audio_source = str(row[self.audio_col]).strip()
        audio_source = self._resolve_audio_path(row["_prefix_dir"], audio_source)

        vie_text = str(row[self.vie_col]) if not pd.isna(row[self.vie_col]) else ""
        eng_text = str(row[self.eng_col]) if (self.eng_col in self.df.columns and not pd.isna(row[self.eng_col])) else None

        # Load & Process (bao gồm augmentation)
        waveform, sr, duration_seconds = self._load_audio(audio_source)
        waveform = self._process_audio(waveform, sr)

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
            "audio_duration_seconds": duration_seconds,
        }

        if self.use_cache:
            self.cache[idx] = result

        return result


def shift_tokens_right(input_ids: torch.Tensor, pad_token_id: int, decoder_start_token_id: int):
    """
    Shift input ids one token to the right.
    """
    shifted_input_ids = input_ids.new_zeros(input_ids.shape)
    shifted_input_ids[:, 1:] = input_ids[:, :-1].clone()
    shifted_input_ids[:, 0] = decoder_start_token_id

    if pad_token_id is None:
        raise ValueError("pad_token_id has to be defined.")
    # replace possible -100 values in labels by `pad_token_id`
    shifted_input_ids.masked_fill_(shifted_input_ids == -100, pad_token_id)

    return shifted_input_ids


@dataclass
class DataCollatorSpeechToText:
    """
    Data collator that will dynamically pad the inputs received and process audio features.
    Now supports on-the-fly SpecAugment using torchaudio's TimeMasking and FrequencyMasking.

    Args:
        feature_extractor: SeamlessM4TFeatureExtractor for audio processing
        processor: AutoProcessor for text tokenization (used for padding)
        padding: Padding strategy for text (default: True for dynamic padding)
        pad_to_multiple_of: Pad to a multiple of this value for efficiency
        target_language: Which language to use as target/labels ("vie" or "en", default: "vie")
        pivot_language: Which language to use as pivot/context ("vie" or "en", default: "eng")
        ignore_index: Value to use for padding in labels (default: -100)
        config: TrainingConfig
        use_spec_augment: whether to apply SpecAugment on-the-fly (default True)
        spec_augment_params: dict of params for torchaudio SpecAugment:
            - freq_mask_width: width of frequency mask (default: 27)
            - n_freq_mask: number of frequency masks (default: 2)
            - time_mask_width: width of time mask (default: 80)
            - n_time_mask: number of time masks (default: 2)
    """
    def __init__(
        self,
        feature_extractor: SeamlessM4TFeatureExtractor,
        processor: AutoProcessor,
        padding: bool = True,
        pad_to_multiple_of: Optional[int] = 8,
        target_language: str = "vie",
        pivot_language: str = "eng",
        ignore_index: int = -100,
        config: TrainingConfig = None,
        use_spec_augment: bool = False,
        spec_augment_params: Optional[Dict[str, Any]] = None,
    ):
        self.feature_extractor = feature_extractor
        self.processor = processor
        self.padding = padding
        self.pad_to_multiple_of = pad_to_multiple_of
        self.target_language = target_language
        self.pivot_language = pivot_language
        self.ignore_index = ignore_index
        self.config = config if config is not None else TrainingConfig()

        # SpecAugment setup (torchaudio)
        self.use_spec_augment = use_spec_augment
        self.spec_augment = None
        if self.use_spec_augment:
            import torchaudio
            import torchaudio.transforms as T

            # Default params if none provided
            default_params = {
                "freq_mask_width": 27,
                "n_freq_mask": 2,
                "time_mask_width": 80,
                "n_time_mask": 2,
            }
            if spec_augment_params is None:
                spec_augment_params = {}
            # Merge defaults
            merged = {**default_params, **spec_augment_params}
            
            # Create torchaudio SpecAugment (TimeMasking + FrequencyMasking)
            freq_mask_width = merged.get("freq_mask_width", 27)
            n_freq_mask = merged.get("n_freq_mask", 2)
            time_mask_width = merged.get("time_mask_width", 80)
            n_time_mask = merged.get("n_time_mask", 2)
            
            # Create wrapper class to apply multiple masks
            class TorchAudioSpecAugment:
                def __init__(self, freq_mask_width, n_freq_mask, time_mask_width, n_time_mask):
                    self.freq_mask = T.FrequencyMasking(freq_mask_param=freq_mask_width)
                    self.time_mask = T.TimeMasking(time_mask_param=time_mask_width)
                    self.n_freq_mask = n_freq_mask
                    self.n_time_mask = n_time_mask
                
                def __call__(self, feats):
                    """
                    Apply SpecAugment to features.
                    feats: (batch, features, time) - torchaudio expects this format
                    """
                    # Apply frequency masking n_freq_mask times
                    for _ in range(self.n_freq_mask):
                        feats = self.freq_mask(feats)
                    # Apply time masking n_time_mask times
                    for _ in range(self.n_time_mask):
                        feats = self.time_mask(feats)
                    return feats
            
            self.spec_augment = TorchAudioSpecAugment(
                freq_mask_width=freq_mask_width,
                n_freq_mask=n_freq_mask,
                time_mask_width=time_mask_width,
                n_time_mask=n_time_mask
            )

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
        Applies SpecAugment on-the-fly (if enabled) after feature extraction.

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

        # audio_features["input_features"] is expected to be a Tensor
        input_feats = audio_features["input_features"]  # Tensor: (batch, seq_len, feat) or (batch, feat, time)

        # Apply SpecAugment if available (torchaudio)
        if self.spec_augment is not None:
            feats = input_feats
            original_shape = feats.shape
            original_dim = feats.dim()
            
            # torchaudio SpecAugment expects (batch, features, time)
            # Handle different input shapes
            if feats.dim() == 2:
                # Single sample: (seq_len, feat) -> (1, feat, seq_len)
                feats = feats.permute(1, 0).unsqueeze(0)  # (1, feat, seq_len)
            elif feats.dim() == 3:
                b, a, c = feats.shape
                # detect probable layout: if seq_len > feat_dim, likely (batch, seq_len, feat)
                if a > c:
                    # (batch, seq_len, feat) -> (batch, feat, seq_len)
                    feats = feats.permute(0, 2, 1)
            
            # Apply SpecAugment (torchaudio expects (batch, features, time))
            augmented = self.spec_augment(feats)
            
            # Restore original shape
            if original_dim == 2:
                # (1, feat, seq_len) -> (seq_len, feat)
                augmented = augmented.squeeze(0).permute(1, 0)
            elif original_dim == 3:
                b, a, c = original_shape
                if a > c:
                    # (batch, feat, seq_len) -> (batch, seq_len, feat)
                    augmented = augmented.permute(0, 2, 1)
            
            # Replace input_features with augmented version
            audio_features["input_features"] = augmented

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

            # Create decoder_input_ids explicitly
            pad_token_id = self.processor.tokenizer.pad_token_id
            
            # Determine decoder_start_token_id
            # 1. Try tokenizer.decoder_start_token_id
            # 2. Fallback to eos_token_id (standard for Seamless/BART)
            decoder_start_token_id = self.processor.tokenizer.eos_token_id
            if hasattr(self.processor.tokenizer, "decoder_start_token_id") and self.processor.tokenizer.decoder_start_token_id is not None:
                decoder_start_token_id = self.processor.tokenizer.decoder_start_token_id
            
            batch["decoder_input_ids"] = shift_tokens_right(
                labels, pad_token_id, decoder_start_token_id
            )
            
            # Create decoder_attention_mask (1 for valid, 0 for pad)
            batch["decoder_attention_mask"] = (batch["decoder_input_ids"] != pad_token_id).long()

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
