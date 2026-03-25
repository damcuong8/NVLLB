"""Optimizer and learning rate scheduler setup."""

import torch
import math
from torch.optim import AdamW, Optimizer
from torch.optim.lr_scheduler import LambdaLR, _LRScheduler
from typing import Dict, Any, Iterator


# Names of parameters that should NOT have weight decay (bias, LayerNorm, etc.)
NO_DECAY_NAMES = ("bias", "LayerNorm.weight", "layer_norm.weight", "norm.weight", "scale")


def _param_requires_weight_decay(name: str) -> bool:
    """True if this parameter should have weight decay applied."""
    return not any(nd in name for nd in NO_DECAY_NAMES)


def get_param_groups_for_weight_decay(
    named_parameters,  # Iterator of (name, param)
    weight_decay: float,
) -> list:
    """Split parameters into two groups: with weight decay and without.
    
    No weight decay for: bias, LayerNorm/layer_norm/norm/scale (standard for transformers).
    """
    decay_params = []
    no_decay_params = []
    for name, param in named_parameters:
        if not param.requires_grad:
            continue
        if _param_requires_weight_decay(name):
            decay_params.append(param)
        else:
            no_decay_params.append(param)
    return [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]


def create_optimizer(
    model: torch.nn.Module,
    optimizer_config: Dict[str, Any],
) -> Optimizer:
    """Create optimizer.
    
    When weight_decay > 0, bias and norm/scale params (LayerNorm, etc.) are
    excluded from weight decay via param groups. No norm_scale config used.
    """
    opt_type = optimizer_config.get('type', 'adamw').lower()
    lr = optimizer_config.get('lr', 5e-5)
    betas = tuple(optimizer_config.get('betas', [0.9, 0.98]))
    eps = optimizer_config.get('eps', 1e-8)
    weight_decay = float(optimizer_config.get('weight_decay', 0.0))
    
    if opt_type == 'adamw':
        if weight_decay > 0:
            param_groups = get_param_groups_for_weight_decay(
                model.named_parameters(),
                weight_decay=weight_decay,
            )
            optimizer = AdamW(param_groups, lr=lr, betas=betas, eps=eps)
        else:
            optimizer = AdamW(
                model.parameters(),
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=0.0,
            )
    else:
        raise ValueError(f"Unknown optimizer type: {opt_type}")
    
    return optimizer


def get_cosine_schedule_with_warmup(
    optimizer: Optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.0,
    last_epoch: int = -1,
) -> _LRScheduler:
    """Create cosine annealing schedule with linear warmup.
    
    LR increases linearly from 0 to max_lr in warmup_steps,
    then decreases following a cosine curve to min_lr_ratio * max_lr.
    """
    def lr_lambda(current_step: int):
        if current_step < num_warmup_steps:
            # Linear warmup
            return float(current_step) / float(max(1, num_warmup_steps))
        # Cosine annealing
        progress = float(current_step - num_warmup_steps) / float(
            max(1, num_training_steps - num_warmup_steps)
        )
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay
    
    return LambdaLR(optimizer, lr_lambda, last_epoch)


def create_lr_scheduler(
    optimizer: Optimizer,
    scheduler_config: Dict[str, Any],
    num_training_steps: int,
) -> _LRScheduler:
    """Create learning rate scheduler."""
    scheduler_type = scheduler_config.get('type', 'cosine_with_warmup')
    
    if scheduler_config.get('num_training_steps') is not None:
        num_training_steps = scheduler_config['num_training_steps']
    
    # Compute warmup steps from ratio
    warmup_ratio = scheduler_config.get('warmup_ratio', 0.1)
    num_warmup_steps = int(num_training_steps * warmup_ratio)
    
    if scheduler_type == 'cosine_with_warmup':
        min_lr_ratio = scheduler_config.get('min_lr_ratio', 0.05)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
            min_lr_ratio=min_lr_ratio,
        )
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    return scheduler
