"""FSDP (Fully Sharded Data Parallel) wrapper."""

import torch
import torch.nn as nn
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    MixedPrecision,
    BackwardPrefetch,
    ShardingStrategy,
    CPUOffload,
)
from torch.distributed.fsdp.wrap import (
    size_based_auto_wrap_policy,
    transformer_auto_wrap_policy,
)
from functools import partial
from typing import Optional


def get_sharding_strategy(strategy_name: str) -> ShardingStrategy:
    """Get FSDP sharding strategy from name."""
    strategies = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
    }
    return strategies.get(strategy_name, ShardingStrategy.FULL_SHARD)


def get_backward_prefetch(prefetch_name: str) -> Optional[BackwardPrefetch]:
    """Get backward prefetch strategy."""
    prefetch_map = {
        "BACKWARD_PRE": BackwardPrefetch.BACKWARD_PRE,
        "BACKWARD_POST": BackwardPrefetch.BACKWARD_POST,
    }
    return prefetch_map.get(prefetch_name, BackwardPrefetch.BACKWARD_PRE)


def get_auto_wrap_policy(policy_name: str, model: nn.Module, min_num_params: float = 1e8):
    """Get auto wrap policy for FSDP.
    
    Args:
        policy_name: "transformer_layer", "size_based", or None
        model: Model to wrap
        min_num_params: Minimum number of parameters for size-based wrapping
    """
    if policy_name == "transformer_layer":
        # Wrap transformer layers (encoder layers, decoder layers)
        # For Wav2Vec2LlamaModel: wrap encoder.layers and llama_decoder.layers
        try:
            from fairseq2.models.transformer import TransformerEncoderLayer, TransformerDecoderLayer
            layer_classes = {TransformerEncoderLayer, TransformerDecoderLayer}
        except ImportError:
            # Fallback: try to find transformer layers in model
            layer_classes = set()
            if hasattr(model, 'encoder') and hasattr(model.encoder, 'layers'):
                if len(model.encoder.layers) > 0:
                    layer_classes.add(type(model.encoder.layers[0]))
            if hasattr(model, 'llama_decoder') and hasattr(model.llama_decoder, 'layers'):
                if len(model.llama_decoder.layers) > 0:
                    layer_classes.add(type(model.llama_decoder.layers[0]))
        
        if layer_classes:
            return transformer_auto_wrap_policy(
                transformer_layer_cls=layer_classes,
            )
        else:
            print("Warning: Could not find transformer layers, falling back to size-based policy")
            return partial(size_based_auto_wrap_policy, min_num_params=int(min_num_params))
    
    elif policy_name == "size_based":
        return partial(size_based_auto_wrap_policy, min_num_params=int(min_num_params))
    
    else:
        # No auto wrap
        return None


def wrap_model_with_fsdp(
    model: nn.Module,
    config: any,
    device: torch.device,
) -> FSDP:
    """Wrap model with FSDP.
    
    Args:
        model: Model to wrap
        config: FSDP config (from config.fsdp)
        device: Device to place model on
        
    Returns:
        FSDP-wrapped model
    """
    # Get sharding strategy
    sharding_strategy = get_sharding_strategy(config.sharding_strategy)
    
    # Get backward prefetch
    backward_prefetch = get_backward_prefetch(config.backward_prefetch)
    
    # Mixed precision
    mixed_precision_policy = None
    if config.mixed_precision:
        # Use bf16 for params, reduce, buffer
        mixed_precision_policy = MixedPrecision(
            param_dtype=torch.bfloat16,
            reduce_dtype=torch.bfloat16,
            buffer_dtype=torch.bfloat16,
        )
    
    # CPU offload
    cpu_offload = None
    if config.cpu_offload:
        cpu_offload = CPUOffload(offload_params=True)
    
    # Auto wrap policy
    auto_wrap_policy = get_auto_wrap_policy(
        policy_name=config.auto_wrap_policy,
        model=model,
        min_num_params=config.min_num_params,
    )
    
    print(f"Wrapping model with FSDP:")
    print(f"  Sharding strategy: {sharding_strategy}")
    print(f"  Backward prefetch: {backward_prefetch}")
    print(f"  Mixed precision: {config.mixed_precision}")
    print(f"  CPU offload: {config.cpu_offload}")
    print(f"  Auto wrap policy: {config.auto_wrap_policy}")
    
    # Wrap model
    fsdp_model = FSDP(
        model,
        sharding_strategy=sharding_strategy,
        mixed_precision=mixed_precision_policy,
        backward_prefetch=backward_prefetch,
        forward_prefetch=config.forward_prefetch,
        cpu_offload=cpu_offload,
        auto_wrap_policy=auto_wrap_policy,
        device_id=device.index if device.type == 'cuda' else None,
        limit_all_gathers=True,
        use_orig_params=False,  # Set True if you need named parameters
    )
    
    return fsdp_model
