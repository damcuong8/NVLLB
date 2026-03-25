"""Model and tokenizer loading utilities."""

import torch
from pathlib import Path
from typing import Tuple, Optional, Dict, Any

from fairseq2.models import load_model
from fairseq2.data.tokenizers import load_tokenizer

# Prefix added by torch.compile to state_dict keys
_COMPILE_PREFIX = "_orig_mod."


def _strip_compile_prefix(state: Dict[str, Any]) -> Dict[str, Any]:
    """Remove torch.compile prefix from state_dict keys so they match the model."""
    if not state:
        return state
    has_prefix = any(k.startswith(_COMPILE_PREFIX) for k in state.keys())
    if not has_prefix:
        return state
    return {
        (k[len(_COMPILE_PREFIX):] if k.startswith(_COMPILE_PREFIX) else k): v
        for k, v in state.items()
    }


def load_model_and_tokenizer(
    model_name: str,
    device: torch.device,
    checkpoint_path: Optional[str] = None,
    tokenizer_name: str = "omniASR_tokenizer_written_v2",
) -> Tuple[torch.nn.Module, object]:
    """Load Wav2Vec2LlamaModel and tokenizer from Meta.
    
    Args:
        model_name: Model card name (e.g., "omniASR_LLM_300M_v2")
        device: Device to load model on
        checkpoint_path: If provided, load from local checkpoint instead of card
        tokenizer_name: Tokenizer name
        
    Returns:
        (model, tokenizer) tuple
    """
    print(f"Loading model: {model_name}")
    
    # Load model from fairseq2
    print(f"Loading from fairseq2 model card: {model_name}")
    model = load_model(model_name, device=device)
    
    # load_model returns the model directly (Wav2Vec2LlamaModel)
    # No need to access .module
    
    # Load checkpoint weights if provided
    if checkpoint_path is not None and Path(checkpoint_path).exists():
        print(f"Loading weights from checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        state = checkpoint.get('model_state_dict') or checkpoint.get('state_dict') or checkpoint
        # Strip torch.compile prefix so keys match the current model
        state = _strip_compile_prefix(state)
        model.load_state_dict(state, strict=True)
        print(f"Loaded checkpoint from {checkpoint_path}")
    
    # Load tokenizer
    print(f"Loading tokenizer: {tokenizer_name}")
    tokenizer = load_tokenizer(tokenizer_name)
    
    print(f"Model loaded. Total parameters: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6:.2f}M")
    
    return model, tokenizer


def get_param_groups_for_optimizer(model: torch.nn.Module):
    """Get parameter groups (can add weight decay exclusions here)."""
    return [{'params': model.parameters()}]
