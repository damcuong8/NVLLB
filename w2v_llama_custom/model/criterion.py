"""Loss functions for S2TT training."""

import torch
import torch.nn as nn
from typing import Dict, Any


class S2TTCriterion(nn.Module):
    """Criterion for Speech-to-Text Translation.
    
    Wav2Vec2LlamaModel computes loss internally, so this criterion
    just wraps the model forward call.
    """
    
    def __init__(
        self,
        pad_idx: int = 0,
        label_smoothing: float = 0.0,
    ):
        super().__init__()
        self.pad_idx = pad_idx
        self.label_smoothing = label_smoothing
    
    def forward(
        self,
        model: nn.Module,
        batch: Any,
    ) -> Dict[str, torch.Tensor]:
        """Compute loss.
        
        Args:
            model: Wav2Vec2LlamaModel (computes loss internally)
            batch: Seq2SeqBatch with source_seqs (audio) and target_seqs (text)
            
        Returns:
            dict with 'loss'
        """
        # Wav2Vec2LlamaModel.forward() returns loss directly
        loss = model(batch)
        
        return {
            'loss': loss,
        }


def create_criterion(
    pad_idx: int = 0,
    label_smoothing: float = 0.0,
) -> S2TTCriterion:
    """Create criterion."""
    return S2TTCriterion(
        pad_idx=pad_idx,
        label_smoothing=label_smoothing,
    )
