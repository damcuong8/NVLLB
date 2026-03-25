"""Activation checkpointing utilities for reducing memory usage."""

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint


def apply_activation_checkpointing(model: nn.Module):
    """Apply activation checkpointing to transformer layers.
    
    This trades compute for memory by recomputing activations during backward pass
    instead of storing them. Reduces memory usage significantly for long sequences.
    
    For Wav2Vec2LlamaModel:
    - Checkpoints encoder layers (w2v2 encoder)
    - Checkpoints decoder layers (llama decoder)
    """
    # Find and wrap encoder layers
    if hasattr(model, 'encoder') and hasattr(model.encoder, 'layers'):
        _wrap_layers_with_checkpoint(model.encoder.layers)
        print(f"Applied activation checkpointing to {len(model.encoder.layers)} encoder layers")
    
    # Find and wrap decoder layers  
    if hasattr(model, 'llama_decoder') and hasattr(model.llama_decoder, 'layers'):
        _wrap_layers_with_checkpoint(model.llama_decoder.layers)
        print(f"Applied activation checkpointing to {len(model.llama_decoder.layers)} decoder layers")


def _wrap_layers_with_checkpoint(layers: nn.ModuleList):
    """Wrap each layer's forward method with gradient checkpointing."""
    for i, layer in enumerate(layers):
        # Store original forward
        original_forward = layer.forward
        
        # Create checkpointed forward
        def make_checkpointed_forward(orig_fwd):
            def checkpointed_forward(*args, **kwargs):
                # Use checkpoint for the forward pass
                # Note: checkpoint doesn't work well with kwargs in older PyTorch
                # So we need to handle this carefully
                def custom_forward(*inputs):
                    return orig_fwd(*inputs, **kwargs)
                
                if len(args) > 0:
                    return checkpoint(custom_forward, *args, use_reentrant=False)
                else:
                    return orig_fwd(*args, **kwargs)
            return checkpointed_forward
        
        layer.forward = make_checkpointed_forward(original_forward)


def apply_activation_checkpointing_simple(model: nn.Module):
    """Simple approach using model's built-in gradient checkpointing if available."""
    # Try to use model's native gradient checkpointing
    if hasattr(model, 'gradient_checkpointing_enable'):
        model.gradient_checkpointing_enable()
        print("Enabled native gradient checkpointing")
        return True
    
    # For fairseq2 models, try setting the flag
    if hasattr(model, 'set_gradient_checkpointing'):
        model.set_gradient_checkpointing(True)
        print("Enabled gradient checkpointing via set_gradient_checkpointing")
        return True
    
    # Fallback to manual wrapping
    apply_activation_checkpointing(model)
    return True
