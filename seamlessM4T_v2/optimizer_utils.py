"""
Optimizer utilities for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import re
import logging
from typing import Optional, List, Tuple

import torch
import torch.nn as nn

from configs import TrainingConfig


logger = logging.getLogger(__name__)


def _get_scope_weight_decay(config: TrainingConfig, scope: str) -> float:
    """Get weight decay value for a parameter scope."""
    if scope == "speech_encoder":
        return (
            config.weight_decay_speech_encoder
            if config.weight_decay_speech_encoder is not None
            else config.weight_decay
        )
    if scope == "text_decoder":
        return (
            config.weight_decay_text_decoder
            if config.weight_decay_text_decoder is not None
            else config.weight_decay
        )
    return config.weight_decay


def _is_no_decay_param(param: nn.Parameter, param_name: str) -> bool:
    """Check if parameter should not have weight decay"""
    param_name_lower = param_name.lower()

    # Check if ends with .bias
    if param_name.endswith(".bias"):
        return True
    
    # Check if contains "norm" (case-insensitive)
    if "norm" in param_name_lower:
        return True

    # Exclude residual scaling/gating params from weight decay.
    #   ffn1_res_proj, ffn1_res_norm, ffn1_res_mix_gate_logit
    #   attn_res_proj, attn_res_norm, attn_res_mix_gate_logit
    #   conv_res_proj, conv_res_norm, conv_res_mix_gate_logit
    #   ffn2_res_proj, ffn2_res_norm, ffn2_res_mix_gate_logit
    #   mlp_res_proj,  mlp_res_norm,  mlp_res_mix_gate_logit
    no_decay_exact_keywords = [
        "ffn1_res_proj",
        "ffn1_res_norm",
        "ffn1_res_mix_gate_logit",
        "attn_res_proj",
        "attn_res_norm",
        "attn_res_mix_gate_logit",
        "conv_res_proj",
        "conv_res_norm",
        "conv_res_mix_gate_logit",
        "ffn2_res_proj",
        "ffn2_res_norm",
        "ffn2_res_mix_gate_logit",
        "mlp_res_proj",
        "mlp_res_norm",
        "mlp_res_mix_gate_logit",
    ]
    if any(keyword in param_name_lower for keyword in no_decay_exact_keywords):
        return True
    
    # Check specific keywords
    no_decay_keywords = [
        "bias",
        "layer_norm",
        "LayerNorm",
        "embedding",
        "embed_tokens",
        "embed_positions",
        "lm_head",
        "embedding_layer_norm",
        "final_layer_norm",
        "self_attn_layer_norm",
        "cross_attention_layer_norm",
        "ffn_layer_norm",
        "residual_layer_norm",
        "depthwise_layer_norm",
    ]
    return any(keyword.lower() in param_name_lower for keyword in no_decay_keywords)


def _collect_params_by_pattern(
    model: nn.Module,
    pattern: str,
    requires_grad_only: bool = True
) -> Tuple[List[nn.Parameter], List[nn.Parameter]]:
    """
    Collect parameters matching a pattern, separated into decay/no_decay groups.
    
    Args:
        model: The model to collect parameters from
        pattern: String pattern to match in parameter names
        requires_grad_only: Only collect parameters with requires_grad=True
        
    Returns:
        Tuple of (decay_params, no_decay_params)
    """
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if requires_grad_only and not param.requires_grad:
            continue
        
        if pattern not in name:
            continue
        
        if _is_no_decay_param(param, name):
            no_decay_params.append(param)
        else:
            decay_params.append(param)
    
    return decay_params, no_decay_params


def _add_param_group(
    param_groups: List[dict],
    params: List[nn.Parameter],
    lr: float,
    weight_decay: float,
    name: str,
    initial_lr: Optional[float] = None
):
    """
    Add a parameter group to the list if params is not empty.
    
    Args:
        param_groups: List to append parameter group to
        params: List of parameters
        lr: Learning rate
        weight_decay: Weight decay value
        name: Name for logging
        initial_lr: Initial learning rate (for scheduler compatibility)
    """
    if params:
        group = {
            "params": params,
            "lr": lr,
            "weight_decay": weight_decay,
            "initial_weight_decay": weight_decay,
            "name": name
        }
        if initial_lr is not None:
            group["initial_lr"] = initial_lr
        param_groups.append(group)


def _add_param_group_to_optimizer(
    optimizer: torch.optim.Optimizer,
    params: List[nn.Parameter],
    lr: float,
    initial_lr: float,
    weight_decay: float,
    name: str,
) -> int:
    """Add a new optimizer param group while preserving scheduler metadata."""
    if not params:
        return 0
    optimizer.add_param_group({
        "params": params,
        "lr": lr,
        "initial_lr": initial_lr,
        "weight_decay": weight_decay,
        "initial_weight_decay": weight_decay,
        "name": name,
    })
    return len(params)


def _create_encoder_layerwise_param_groups(model: nn.Module, config: TrainingConfig, encoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise learning rate decay for encoder"""
    param_groups = []
    
    # Organize encoder parameters by layer
    encoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    other_encoder_params = {"decay": [], "no_decay": []}  # feature_projection, adapter, etc.
    
    # Get number of encoder layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24  # default
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            # Check if it's a layer parameter
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append(param)
            else:
                # Other encoder params (feature_projection, adapter, etc.)
                other_encoder_params[param_key].append(param)
    
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")

    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        # Higher layers get higher LR
        layer_lr = encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, encoder_weight_decay, f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
        
        logger.info(f"  Encoder layer {layer_idx}: lr={layer_lr:.2e} (base={encoder_lr:.2e}, decay_rate={config.layer_wise_lr_decay_rate})")
    
    # Add other encoder params (use top layer LR)
    _add_param_group(param_groups, other_encoder_params["decay"], encoder_lr, encoder_weight_decay, "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], encoder_lr, 0.0, "encoder_other_no_decay")
    
    return param_groups


def _create_stage_b_layerwise_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise LR for Stage B (encoder + unfrozen decoder layers)"""
    param_groups = []
    
    # Organize parameters by type and layer
    encoder_layer_params = {}
    other_encoder_params = {"decay": [], "no_decay": []}
    decoder_layer_params = {}
    other_decoder_params = {"decay": [], "no_decay": []}
    
    # Get number of layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24
    
    num_decoder_layers = len(model.text_decoder.layers) if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append(param)
            else:
                other_encoder_params[param_key].append(param)
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                decoder_layer_params[layer_idx][param_key].append(param)
        elif "lm_head" in name or "text_decoder" in name:
            other_decoder_params[param_key].append(param)
    
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")

    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr = config.encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, encoder_weight_decay, f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
    
    # Add other encoder params
    _add_param_group(param_groups, other_encoder_params["decay"], config.encoder_lr, encoder_weight_decay, "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], config.encoder_lr, 0.0, "encoder_other_no_decay")
    
    # Add decoder layer params with layer-wise LR (only for unfrozen layers)
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr = decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["decay"],
            layer_lr, decoder_weight_decay, f"decoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"decoder_layer_{layer_idx}_no_decay"
        )
        logger.info(f"  Decoder layer {layer_idx}: lr={layer_lr:.2e} (base={decoder_lr:.2e})")
    
    # Add other decoder params
    _add_param_group(param_groups, other_decoder_params["decay"], decoder_lr, decoder_weight_decay, "decoder_other_decay")
    _add_param_group(param_groups, other_decoder_params["no_decay"], decoder_lr, 0.0, "decoder_other_no_decay")
    
    return param_groups


def create_optimizer_stage_a(model: nn.Module, config: TrainingConfig, lr: Optional[float] = None) -> torch.optim.AdamW:
    """
    Create optimizer for Stage A (encoder-only training).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override learning rate (if None, uses config.encoder_lr)
        
    Returns:
        AdamW optimizer
    """
    if lr is None:
        lr = config.encoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        # Layer-wise learning rate decay for encoder
        param_groups = _create_encoder_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage A optimizer with layer-wise LR decay: encoder_top_lr={lr:.2e}")
    else:
        # Standard: all encoder params with same LR
        encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "", requires_grad_only=True)
        _add_param_group(
            param_groups, encoder_decay, lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay"
        )
        _add_param_group(param_groups, encoder_no_decay, lr, 0.0, "encoder_no_decay")
        logger.info(f"Stage A optimizer: encoder_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")
    
    return torch.optim.AdamW(
        param_groups,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps
    )


def create_optimizer_stage_b(model: nn.Module, config: TrainingConfig, lr: Optional[float] = None) -> torch.optim.AdamW:
    """
    Create optimizer for Stage B (encoder + top decoder layers).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override decoder learning rate (if None, uses config.decoder_lr)
        
    Returns:
        AdamW optimizer
    """
    if lr is None:
        lr = config.decoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        # Layer-wise learning rate decay for both encoder and decoder
        param_groups = _create_stage_b_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage B optimizer with layer-wise LR decay: encoder_top_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    else:
        # Standard: encoder + decoder with two different LRs
        encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "speech_encoder")
        decoder_decay, decoder_no_decay = _collect_params_by_pattern(model, "")
        
        # Remove encoder params from decoder lists
        encoder_params_set = set(encoder_decay + encoder_no_decay)
        decoder_decay = [p for p in decoder_decay if p not in encoder_params_set]
        decoder_no_decay = [p for p in decoder_no_decay if p not in encoder_params_set]
        
        # Add encoder params with encoder_lr
        _add_param_group(
            param_groups, encoder_decay, config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay"
        )
        _add_param_group(param_groups, encoder_no_decay, config.encoder_lr, 0.0, "encoder_no_decay")
        
        # Add decoder params with decoder_lr
        _add_param_group(
            param_groups, decoder_decay, lr, _get_scope_weight_decay(config, "text_decoder"), "decoder_top_decay"
        )
        _add_param_group(param_groups, decoder_no_decay, lr, 0.0, "decoder_top_no_decay")
        logger.info(f"Stage B optimizer: encoder_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")
    
    # DEBUG: Print detailed LR information
    logger.info("="*80)
    logger.info("🔍 DEBUG: Stage B Optimizer Learning Rates")
    logger.info("="*80)
    logger.info(f"  config.encoder_lr: {config.encoder_lr:.2e}")
    logger.info(f"  config.decoder_lr: {config.decoder_lr:.2e}")
    logger.info(f"  decoder_top_lr (used): {lr:.2e}")
    logger.info(f"  use_layer_wise_lr_decay: {config.use_layer_wise_lr_decay}")
    logger.info("="*80)
    
    return torch.optim.AdamW(
        param_groups,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps
    )


def create_optimizer_stage_c(
    model: nn.Module,
    config: TrainingConfig,
    lr: Optional[float] = None
) -> torch.optim.AdamW:
    """
    Create optimizer for Stage C (full model training with optional layer-wise LR decay).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override decoder learning rate (if None, uses config.decoder_lr)
        
    Returns:
        AdamW optimizer
    """
    if lr is None:
        lr = config.decoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        # Layer-wise learning rate decay (higher LR for top layers)
        param_groups = _create_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage C optimizer with layer-wise LR decay: encoder_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    else:
        # Standard: encoder + all decoder with two different LRs
        param_groups = _create_standard_param_groups(model, config, lr)
        logger.info(f"Stage C optimizer: encoder_lr={config.encoder_lr:.2e}, decoder_full_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")
    
    return torch.optim.AdamW(
        param_groups,
        betas=(config.adam_beta1, config.adam_beta2),
        eps=config.adam_eps
    )


def _create_layerwise_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise learning rate decay for Stage C"""
    param_groups = []
    
    # Organize parameters by type and layer
    encoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    other_encoder_params = {"decay": [], "no_decay": []}
    decoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    lm_head_params = {"decay": [], "no_decay": []}
    
    # Get number of layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24
    
    num_decoder_layers = len(model.text_decoder.layers) if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            # Check if it's a layer parameter
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append(param)
            else:
                # Other encoder params (feature_projection, adapter, etc.)
                other_encoder_params[param_key].append(param)
        elif "lm_head" in name:
            lm_head_params[param_key].append(param)
        elif "text_decoder.layers" in name:
            # Extract layer index
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                decoder_layer_params[layer_idx][param_key].append(param)
    
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")

    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr = config.encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, encoder_weight_decay, f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
        logger.info(f"  Encoder layer {layer_idx}: lr={layer_lr:.2e} (base={config.encoder_lr:.2e})")
    
    # Add other encoder params (use top layer LR)
    _add_param_group(param_groups, other_encoder_params["decay"], config.encoder_lr, encoder_weight_decay, "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], config.encoder_lr, 0.0, "encoder_other_no_decay")
    
    # Add decoder layer params with layer-wise LR
    for layer_idx in sorted(decoder_layer_params.keys()):
        # Higher layers get higher LR
        layer_lr = decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["decay"],
            layer_lr, decoder_weight_decay, f"decoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"decoder_layer_{layer_idx}_no_decay"
        )
    
    # Add lm_head params
    _add_param_group(param_groups, lm_head_params["decay"], decoder_lr, decoder_weight_decay, "lm_head_decay")
    _add_param_group(param_groups, lm_head_params["no_decay"], decoder_lr, 0.0, "lm_head_no_decay")
    
    return param_groups


def _create_standard_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create standard parameter groups (encoder vs decoder)"""
    param_groups = []
    
    encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "speech_encoder")
    
    # All other params are decoder/lm_head
    decoder_decay, decoder_no_decay = _collect_params_by_pattern(model, "")
    encoder_params_set = set(encoder_decay + encoder_no_decay)
    decoder_decay = [p for p in decoder_decay if p not in encoder_params_set]
    decoder_no_decay = [p for p in decoder_no_decay if p not in encoder_params_set]
    
    # Add encoder params
    _add_param_group(
        param_groups, encoder_decay, config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay"
    )
    _add_param_group(param_groups, encoder_no_decay, config.encoder_lr, 0.0, "encoder_no_decay")
    
    # Add decoder params
    _add_param_group(
        param_groups, decoder_decay, decoder_lr, _get_scope_weight_decay(config, "text_decoder"), "decoder_full_decay"
    )
    _add_param_group(param_groups, decoder_no_decay, decoder_lr, 0.0, "decoder_full_no_decay")
    
    return param_groups


def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    stage: str = "A",
    lr: Optional[float] = None
) -> torch.optim.AdamW:
    """
    Create optimizer for specific training stage.
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        stage: Training stage ("A", "B", or "C")
        lr: Override learning rate (if None, uses config default for stage)
        
    Returns:
        AdamW optimizer
    """
    if stage == "A":
        return create_optimizer_stage_a(model, config, lr)
    elif stage == "B":
        return create_optimizer_stage_b(model, config, lr)
    elif stage == "C":
        return create_optimizer_stage_c(model, config, lr)
    else:
        raise ValueError(f"Unknown stage: {stage}. Must be 'A', 'B', or 'C'")


def add_new_param_groups_to_optimizer(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    config: TrainingConfig,
    stage: str,
    current_lr_multiplier: float,
    round_idx: Optional[int] = None
) -> int:
    """
    Add new trainable parameters to existing optimizer when unfreezing layers.
    
    Args:
        optimizer: Existing optimizer
        model: The model
        config: Training config
        stage: Current stage ("B" or "C")
        current_lr_multiplier: Current LR multiplier from scheduler
        round_idx: Optional round index for Stage B
    
    Returns:
        Number of new parameters added
    """
    # Get current params already in optimizer
    existing_params = set()
    for group in optimizer.param_groups:
        existing_params.update(group['params'])
    
    # Collect new params as (name, param) tuples
    new_params = [(name, param) for name, param in model.named_parameters() 
                  if param.requires_grad and param not in existing_params]
    
    if not new_params:
        logger.info("No new trainable parameters found to add to optimizer.")
        return 0
    
    added_count = 0
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")
    
    # Apply layer-wise LR decay if enabled
    if config.use_layer_wise_lr_decay:
        if stage == "A":
            added_count = _add_encoder_layerwise_params(optimizer, config, new_params, current_lr_multiplier)
        elif stage == "B":
            added_count = _add_stage_b_layerwise_params(optimizer, config, new_params, current_lr_multiplier)
        elif stage == "C":
            added_count = _add_layerwise_params(optimizer, model, config, new_params, current_lr_multiplier)
        else:
            added_count = _add_standard_params(optimizer, config, new_params, stage, current_lr_multiplier)
    else:
        # Standard (non-layerwise) addition
        added_count = _add_standard_params(optimizer, config, new_params, stage, current_lr_multiplier)
    
    logger.info(f"✓ Total new parameters added to optimizer: {added_count}")
    return added_count


def _add_layerwise_params(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new parameters with layer-wise LR decay"""
    logger.info(f"Stage C: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    # Separate params by type and layer
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    decoder_layer_params = {}
    other_decoder_params = {'decay': [], 'no_decay': []}
    
    # Get number of layers
    num_encoder_layers = 24  # default, will be inferred from params
    num_decoder_layers = len(model.text_decoder.layers) if model is not None and hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append(param)
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append(param)
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                decoder_layer_params[layer_idx][key].append(param)
            else:
                other_decoder_params[key].append(param)
        else:
            other_decoder_params[key].append(param)
    
    added_count = 0
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")

    # Add encoder layer params with layer-wise LR
    encoder_lr_base = config.encoder_lr
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = encoder_weight_decay if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added encoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other encoder params
    encoder_other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = encoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                other_encoder_params[key],
                encoder_other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    # Add decoder layer params with layer-wise LR
    base_decoder_lr = config.decoder_lr
    
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr_base = base_decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if decoder_layer_params[layer_idx][key]:
                wd = decoder_weight_decay if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    decoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"decoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added decoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other decoder params (lm_head, etc.)
    other_lr_adjusted = base_decoder_lr * current_multiplier
    
    for key in ['decay', 'no_decay']:
        if other_decoder_params[key]:
            wd = decoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                other_decoder_params[key],
                other_lr_adjusted,
                base_decoder_lr,
                wd,
                f"decoder_other_{key}",
            )
    
    return added_count


def _add_standard_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    stage: str,
    current_multiplier: float
) -> int:
    """Add new parameters with standard (non-layerwise) LR or layerwise if enabled"""
    if config.use_layer_wise_lr_decay:
        # Use layer-wise LR even when adding params incrementally
        if stage == "A":
            return _add_encoder_layerwise_params(optimizer, config, new_params, current_multiplier)
        elif stage == "B":
            return _add_stage_b_layerwise_params(optimizer, config, new_params, current_multiplier)
        elif stage == "C":
            # Already handled by _add_layerwise_params
            return _add_layerwise_params(optimizer, None, config, new_params, current_multiplier)
    
    # Standard (non-layerwise) addition
    logger.info(f"Stage {stage}: Standard param addition (current multiplier: {current_multiplier:.4f})")
    
    # Simple separation: encoder vs decoder
    encoder_params = {'decay': [], 'no_decay': []}
    decoder_params = {'decay': [], 'no_decay': []}
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            encoder_params[key].append(param)
        else:
            decoder_params[key].append(param)
    
    # Determine base LR
    encoder_lr_base = config.encoder_lr
    decoder_lr_base = config.decoder_lr
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")
    
    # Adjust with current multiplier
    encoder_lr_adjusted = encoder_lr_base * current_multiplier
    decoder_lr_adjusted = decoder_lr_base * current_multiplier
    
    added_count = 0
    
    # Add encoder params
    for key in ['decay', 'no_decay']:
        if encoder_params[key]:
            wd = encoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                encoder_params[key],
                encoder_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_{key}",
            )
    
    # Add decoder params
    for key in ['decay', 'no_decay']:
        if decoder_params[key]:
            wd = decoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                decoder_params[key],
                decoder_lr_adjusted,
                decoder_lr_base,
                wd,
                f"decoder_{key}",
            )
    
    logger.info(f"Added {added_count} params - Encoder: base={encoder_lr_base:.2e}/current={encoder_lr_adjusted:.2e}, "
                f"Decoder: base={decoder_lr_base:.2e}/current={decoder_lr_adjusted:.2e}")
    
    # DEBUG: Print detailed LR information for Stage B
    if stage == "B":
        logger.info("="*80)
        logger.info("🔍 DEBUG: Stage B Decoder Learning Rate Verification")
        logger.info("="*80)
        logger.info(f"  config.decoder_lr: {config.decoder_lr:.2e}")
        logger.info(f"  decoder_lr_base: {decoder_lr_base:.2e}")
        logger.info(f"  decoder_lr_adjusted (with multiplier {current_multiplier:.4f}): {decoder_lr_adjusted:.2e}")
        logger.info(f"  Number of decoder params added: {sum(len(decoder_params[k]) for k in decoder_params)}")
        logger.info("="*80)
    
    return added_count


def _add_encoder_layerwise_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new encoder parameters with layer-wise LR"""
    logger.info(f"Stage A: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    
    # Get number of encoder layers
    num_encoder_layers = 24  # default, will be inferred from params if possible
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append(param)
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append(param)
    
    added_count = 0
    encoder_lr_base = config.encoder_lr
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    
    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = encoder_weight_decay if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added encoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other encoder params
    other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = encoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                other_encoder_params[key],
                other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    return added_count


def _add_stage_b_layerwise_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new parameters for Stage B with layer-wise LR"""
    logger.info(f"Stage B: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    decoder_layer_params = {}
    other_decoder_params = {'decay': [], 'no_decay': []}
    
    num_encoder_layers = 24
    num_decoder_layers = 24
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append(param)
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append(param)
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                decoder_layer_params[layer_idx][key].append(param)
                num_decoder_layers = max(num_decoder_layers, layer_idx + 1)
            else:
                other_decoder_params[key].append(param)
        else:
            other_decoder_params[key].append(param)
    
    added_count = 0
    encoder_weight_decay = _get_scope_weight_decay(config, "speech_encoder")
    decoder_weight_decay = _get_scope_weight_decay(config, "text_decoder")
    
    # Add encoder layer params
    encoder_lr_base = config.encoder_lr
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = encoder_weight_decay if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
    
    # Add other encoder params
    encoder_other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = encoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                other_encoder_params[key],
                encoder_other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    # Add decoder layer params
    decoder_lr_base = config.decoder_lr
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr_base = decoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if decoder_layer_params[layer_idx][key]:
                wd = decoder_weight_decay if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    decoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"decoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added decoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other decoder params
    decoder_other_lr_adjusted = decoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_decoder_params[key]:
            wd = decoder_weight_decay if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                other_decoder_params[key],
                decoder_other_lr_adjusted,
                decoder_lr_base,
                wd,
                f"decoder_other_{key}",
            )
    
    return added_count
