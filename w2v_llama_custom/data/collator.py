"""Collate function for batching."""

import torch
from typing import List, Dict, Any
from fairseq2.datasets.batch import Seq2SeqBatch


class S2TTCollator:
    """Collate function that pads audio and text, creates Seq2SeqBatch.
    
    This creates a batch compatible with Wav2Vec2LlamaModel from Meta.
    
    Wav2Vec2LlamaModel expects Seq2SeqBatch with:
    - source_seqs: (batch, max_audio_len) - audio waveform
    - source_seq_lens: list[int] - actual audio lengths
    - target_seqs: (batch, max_target_len) - text token ids
    - target_seq_lens: list[int] - actual text lengths
    - example: dict - metadata (target_text, source_text, etc.)
    """
    
    def __init__(self, pad_idx: int = 0):
        self.pad_idx = pad_idx
    
    def __call__(self, samples: List[Dict[str, Any]]) -> Seq2SeqBatch:
        """Collate list of samples into a batch.
        
        Args:
            samples: List of dicts from dataset, each with:
                - audio: torch.Tensor (num_samples,)
                - audio_len: int
                - target_ids: torch.Tensor (seq_len,)
                - target_len: int
                - target_text: str
                - source_text: str
            
        Returns:
            Seq2SeqBatch compatible with Wav2Vec2LlamaModel
        """
        batch_size = len(samples)
        
        # Get max lengths
        max_audio_len = max(s['audio_len'] for s in samples)
        max_target_len = max(s['target_len'] for s in samples)
        
        # Pad audio (source)
        audio_batch = []
        audio_lens = []
        for s in samples:
            audio = s['audio']
            audio_len = s['audio_len']
            # Pad to max_audio_len
            if audio_len < max_audio_len:
                padding = torch.zeros(max_audio_len - audio_len, dtype=audio.dtype)
                audio = torch.cat([audio, padding])
            audio_batch.append(audio)
            audio_lens.append(audio_len)  # Keep as int for list[int]
        
        source_seqs = torch.stack(audio_batch)  # (batch, max_audio_len)
        source_seq_lens = audio_lens  # list[int]
        
        # Pad target sequences
        target_batch = []
        target_lens = []
        for s in samples:
            target_ids = s['target_ids']
            target_len = s['target_len']
            # Pad to max_target_len
            if target_len < max_target_len:
                padding = torch.full((max_target_len - target_len,), self.pad_idx, dtype=target_ids.dtype)
                target_ids = torch.cat([target_ids, padding])
            target_batch.append(target_ids)
            target_lens.append(target_len)  # Keep as int for list[int]
        
        target_seqs = torch.stack(target_batch)  # (batch, max_target_len)
        target_seq_lens = target_lens  # list[int]
        
        # Collect metadata for example dict
        example = {
            'target_text': [s['target_text'] for s in samples],
            'source_text': [s['source_text'] for s in samples],
            # omniASR_LLM_300M_v2 is LID model and requires `lang` in batch.example.
            # For S2TT Bahnar -> Vietnamese, decoder language is fixed to Vietnamese.
            'lang': ['vie_Latn'] * batch_size,
        }
        
        # Create Seq2SeqBatch with correct parameter names
        batch = Seq2SeqBatch(
            source_seqs=source_seqs,           # (batch, max_audio_len)
            source_seq_lens=source_seq_lens,   # list[int]
            target_seqs=target_seqs,           # (batch, max_target_len)
            target_seq_lens=target_seq_lens,   # list[int]
            example=example,
        )
        
        return batch
