"""
Learning rate scheduler utilities for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import math
import logging
from typing import Callable, Optional

import torch
from torch.optim.lr_scheduler import LRScheduler

from configs import TrainingConfig


logger = logging.getLogger(__name__)

try:
    from torch.optim.lr_scheduler import _warn_get_lr_called_within_step
except ImportError:  # pragma: no cover
    def _warn_get_lr_called_within_step(_scheduler) -> None:
        return


class GroupInitialLambdaLR(LRScheduler):
    """
    Shared warmup/cosine schedule applied per param group: at each step,
    ``lr = initial_lr * lr_lambda(last_epoch)`` using each group's own
    ``initial_lr`` (read every step).

    Unlike :class:`~torch.optim.lr_scheduler.LambdaLR`, new parameter groups
    added later via ``optimizer.add_param_group`` are included automatically;
    no need to resize the scheduler's internal ``base_lrs`` list.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        lr_lambda: Callable[[int], float],
        last_epoch: int = -1,
    ) -> None:
        self.lr_lambda = lr_lambda
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        _warn_get_lr_called_within_step(self)
        m = float(self.lr_lambda(self.last_epoch))
        out: list[float] = []
        for group in self.optimizer.param_groups:
            base = group["initial_lr"]
            if isinstance(base, torch.Tensor):
                out.append(float(m * base))
            else:
                out.append(m * float(base))
        return out


def get_current_lr_multiplier(
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1
) -> float:
    """
    Calculate the current LR multiplier based on cosine schedule.
    
    Args:
        global_step: Current training step
        total_steps: Total number of training steps
        warmup_steps: Number of warmup steps
        min_lr_ratio: Minimum LR ratio (default 0.1)
    
    Returns:
        Current multiplier for learning rate
    """
    # Warmup phase: linear 0 -> 1
    if global_step < warmup_steps:
        return float(global_step) / float(max(1, warmup_steps))
    
    # Cosine decay phase: 1 -> min_lr_ratio
    progress = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)


def create_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    num_training_steps: int,
    warmup_steps: Optional[int] = None,
    min_lr_ratio: Optional[float] = None,
) -> GroupInitialLambdaLR:
    """
    Create LR scheduler: linear warmup -> cosine decay to min_lr_ratio.
    
    Args:
        optimizer: torch optimizer
        config: training config
        num_training_steps: total training steps (batches)
        warmup_steps: steps for linear warmup; if None uses config defaults
        min_lr_ratio: final LR ratio relative to base_lr; if None uses config default
        
    Returns:
        :class:`GroupInitialLambdaLR` (safe when ``add_param_group`` is used mid-training)
    """
    if warmup_steps is None:
        warmup_steps = max(config.min_warmup_steps, int(config.warmup_ratio * num_training_steps))
    
    if min_lr_ratio is None:
        min_lr_ratio = config.min_lr_ratio
    
    def lr_lambda(step: int):
        # warmup phase: linear 0 -> 1
        if step < warmup_steps:
            multiplier = float(step) / float(max(1, warmup_steps))
            return multiplier
        # cosine decay phase: 1 -> min_lr_ratio
        progress = float(step - warmup_steps) / float(max(1, num_training_steps - warmup_steps))
        cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
        multiplier = float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)
        # Debug logging
        if step == warmup_steps or step % 100 == 0:
            logger.debug(f"[Scheduler] Step {step}: cosine decay, progress={progress:.4f}, multiplier={multiplier:.6f}")
        return multiplier

    scheduler = GroupInitialLambdaLR(optimizer, lr_lambda)

    logger.info(
        f"Created cosine scheduler with {warmup_steps} warmup steps out of {num_training_steps} total steps, "
        f"min_lr_ratio={min_lr_ratio}"
    )

    return scheduler
