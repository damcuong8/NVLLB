"""
Training stage setup utilities for curriculum learning
Extracted from train_kaggle.py for better modularity
"""

import logging
from typing import Optional

import torch.nn as nn

from configs import TrainingConfig


logger = logging.getLogger(__name__)


def _log_trainable_breakdown(model: nn.Module):
    """Log compact trainable-parameter breakdown for debugging stage setup."""
    buckets = {
        "speech_encoder": 0,
        "text_decoder": 0,
        "text_encoder": 0,
        "lm_head": 0,
        "attn_res": 0,
        "others": 0,
    }
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        n = param.numel()
        if "speech_encoder" in name:
            buckets["speech_encoder"] += n
        elif "text_decoder" in name:
            buckets["text_decoder"] += n
        elif "text_encoder" in name:
            buckets["text_encoder"] += n
        elif "lm_head" in name:
            buckets["lm_head"] += n
        else:
            buckets["others"] += n

        if "attn_res" in name or "residual" in name:
            buckets["attn_res"] += n

    logger.info(
        "Trainable breakdown | speech_encoder=%s | text_decoder=%s | text_encoder=%s | lm_head=%s | attn_res=%s | others=%s",
        f"{buckets['speech_encoder']:,}",
        f"{buckets['text_decoder']:,}",
        f"{buckets['text_encoder']:,}",
        f"{buckets['lm_head']:,}",
        f"{buckets['attn_res']:,}",
        f"{buckets['others']:,}",
    )


def freeze_module(module: nn.Module, freeze: bool = True):
    """
    Freeze or unfreeze a module.
    
    Args:
        module: Module to freeze/unfreeze
        freeze: If True, freeze the module; if False, unfreeze it
    """
    for param in module.parameters():
        param.requires_grad = not freeze
    if freeze:
        module.eval()


def setup_stage_a(model: nn.Module, config: TrainingConfig):
    """
    Stage A: Freeze decoder, train only encoder
    - text_decoder frozen
    - lm_head optionally frozen
    - speech_encoder trainable
    
    Args:
        model: The model to configure
        config: Training configuration
    """
    logger.info("="*70)
    logger.info("Setting up Stage A: Encoder-only training")
    logger.info("="*70)
    
    # Freeze text decoder
    freeze_module(model.text_decoder, freeze=True)
    logger.info("✓ Text decoder frozen")
    
    # Freeze lm_head
    freeze_module(model.lm_head, freeze=True)
    logger.info("✓ LM head frozen")
    
    # Unfreeze speech encoder
    freeze_module(model.speech_encoder, freeze=False)
    model.speech_encoder.train()
    logger.info("✓ Speech encoder trainable")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    _log_trainable_breakdown(model)


def setup_stage_b(
    model: nn.Module,
    config,
    round_idx: Optional[int] = None,
    total_rounds: Optional[int] = None,
    per_round: Optional[int] = None,
    num_layers: Optional[int] = None
):
    """
    Unfreeze from top (highest index) downwards.

    - config.unfreeze_top_k is interpreted as `per_round` (layers to open each round)
      unless explicit per_round argument is provided.
    - If round_idx is None: unfreeze ALL decoder layers (same as original 'open all').
    - Otherwise: unfreeze cumulatively the top `per_round * (round_idx + 1)` layers.
    """
    logger.info("=" * 70)
    if round_idx is not None:
        logger.info(f"Stage B (top-down) — round {round_idx+1} — unfreezing top layers (per round = {per_round or getattr(config, 'unfreeze_top_k', None)})")
    else:
        logger.info("Stage B (top-down) — unfreezing ALL decoder layers")
    logger.info("=" * 70)

    # infer num_layers if not provided
    actual_num_layers = len(getattr(model, "text_decoder").layers)
    if num_layers is None:
        num_layers = actual_num_layers
    elif actual_num_layers != num_layers:
        logger.warning(
            f"num_layers={num_layers} but model.text_decoder has {actual_num_layers} layers. Using actual number of layers."
        )
        num_layers = actual_num_layers

    # determine per_round (how many layers to open each round)
    per_round = per_round if per_round is not None else getattr(config, "unfreeze_top_k", None)
    if per_round is None:
        raise ValueError("per_round (number of layers to unfreeze per round) must be provided either as arg or config.unfreeze_top_k")

    # If round_idx is None -> unfreeze all decoder layers
    if round_idx is None:
        for i in range(num_layers):
            freeze_module(model.text_decoder.layers[i], freeze=False)
            logger.info(f"✓ Unfroze decoder layer {i}")
        # also unfreeze lm_head
        freeze_module(model.lm_head, freeze=False)
        logger.info("✓ LM head unfrozen")
    else:
        # validate round_idx
        if round_idx < 0:
            raise ValueError(f"round_idx must be >= 0, got {round_idx}")

        # how many top layers total to unfreeze up through this round (cumulative)
        num_to_unfreeze = per_round * (round_idx + 1)
        # cap to available layers
        num_to_unfreeze = min(num_to_unfreeze, num_layers)

        if num_to_unfreeze == 0:
            logger.info(f"No layers to unfreeze in round {round_idx} (per_round={per_round}).")
        else:
            # absolute start index (inclusive) of layers to unfreeze:
            # topmost layer index = num_layers - 1
            # we want to unfreeze the top `num_to_unfreeze` layers -> indices [num_layers - num_to_unfreeze, num_layers)
            abs_start = max(num_layers - num_to_unfreeze, 0)
            abs_end = num_layers  # exclusive
            for i in range(abs_start, abs_end):
                if i < len(model.text_decoder.layers):
                    freeze_module(model.text_decoder.layers[i], freeze=False)
                    logger.info(f"✓ Unfroze decoder layer {i} (round {round_idx})")
                else:
                    logger.warning(f"Skipping layer index {i} because model only has {len(model.text_decoder.layers)} layers.")
            # unfreeze lm_head once we unfreeze any decoder layer
            freeze_module(model.lm_head, freeze=False)
            logger.info("✓ LM head unfrozen")

    # Count trainable parameters (optional)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    _log_trainable_breakdown(model)


def setup_stage_c(model: nn.Module, config: TrainingConfig):
    """
    Stage C: Unfreeze all decoder layers (full fine-tune)
    - Keep speech_encoder trainable
    - Unfreeze all decoder layers + lm_head
    
    Args:
        model: The model to configure
        config: Training configuration
    """
    logger.info("="*70)
    logger.info("Setting up Stage C: Full decoder unfrozen")
    logger.info("="*70)
    
    # Unfreeze entire text decoder
    freeze_module(model.text_decoder, freeze=False)
    model.text_decoder.train()
    logger.info("✓ All decoder layers unfrozen")
    
    # Unfreeze lm_head
    freeze_module(model.lm_head, freeze=False)
    logger.info("✓ LM head unfrozen")
    
    # Count trainable parameters
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    logger.info(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({100*trainable_params/total_params:.2f}%)")
    _log_trainable_breakdown(model)


def _safe_progress(value: float, length: int) -> float:
    if length <= 0:
        return 1.0 if value > 0 else 0.0
    progress = value / max(1, length)
    return max(0.0, min(progress, 1.0))


def _get_kd_alpha_global(
    config: TrainingConfig,
    global_step: int,
    stage_steps: dict[str, int],
) -> float:
    stage_a = max(0, stage_steps.get("A", 0))
    stage_b = max(0, stage_steps.get("B", 0))
    stage_c = max(0, stage_steps.get("C", 0))

    total_training_steps = stage_a + stage_b + stage_c
    clamped_step = max(0, min(global_step, total_training_steps))

    if clamped_step <= stage_a:
        progress = _safe_progress(clamped_step, stage_a)
        return config.kd_alpha_stage_a + progress * (config.kd_alpha_stage_b - config.kd_alpha_stage_a)
    elif clamped_step <= stage_a + stage_b:
        progress = _safe_progress(clamped_step - stage_a, stage_b)
        return config.kd_alpha_stage_b + progress * (config.kd_alpha_stage_c_start - config.kd_alpha_stage_b)
    else:
        progress = _safe_progress(clamped_step - stage_a - stage_b, stage_c)
        return config.kd_alpha_stage_c_start + progress * (config.kd_alpha_stage_c_end - config.kd_alpha_stage_c_start)


def get_kd_alpha(
    config: TrainingConfig,
    stage: str,
    step_in_stage: int,
    total_steps_in_stage: int,
    global_step: Optional[int] = None,
    stage_steps: Optional[dict[str, int]] = None,
) -> float:
    """
    Get dynamic KD alpha based on current stage and progress
    
    Args:
        config: Training configuration
        stage: Current stage ("A", "B", or "C")
        step_in_stage: Current step within the stage
        total_steps_in_stage: Total steps for this stage
        global_step: Optional global step (optimizer updates across all stages)
        stage_steps: Optional dict containing stage lengths {"A": int, "B": int, "C": int}
        
    Returns:
        KD alpha weight
    """
    if global_step is not None and stage_steps:
        return _get_kd_alpha_global(config, global_step, stage_steps)

    if stage == "A":
        # Linear decay from kd_alpha_stage_a to kd_alpha_stage_b
        progress = step_in_stage / max(1, total_steps_in_stage)
        alpha = config.kd_alpha_stage_a + progress * (config.kd_alpha_stage_b - config.kd_alpha_stage_a)
        return alpha
    elif stage == "B":
        progress = step_in_stage / max(1, total_steps_in_stage)
        alpha = config.kd_alpha_stage_b + progress * (config.kd_alpha_stage_c_start- config.kd_alpha_stage_b)
        return alpha
    elif stage == "C":
        # Linear decay from start to end
        progress = step_in_stage / max(1, total_steps_in_stage)
        alpha = config.kd_alpha_stage_c_start + progress * (config.kd_alpha_stage_c_end - config.kd_alpha_stage_c_start)
        return alpha
    else:
        return 1.0

