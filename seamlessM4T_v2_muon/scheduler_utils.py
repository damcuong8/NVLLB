"""
Learning rate scheduler utilities for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import logging
import math
from typing import Optional

import torch
from torch.optim.lr_scheduler import LRScheduler

from configs import TrainingConfig


logger = logging.getLogger(__name__)

try:
    from torch.optim.lr_scheduler import _warn_get_lr_called_within_step
except ImportError:  # pragma: no cover
    def _warn_get_lr_called_within_step(_scheduler) -> None:
        return


def get_current_lr_multiplier(
    global_step: int,
    total_steps: int,
    warmup_steps: int,
    min_lr_ratio: float = 0.1,
) -> float:
    """
    LR multiplier: linear warmup 0→1, then cosine decay 1→min_lr_ratio.
    Shared by :class:`GroupCosineWarmupLR` and logging utilities.
    """
    if global_step < warmup_steps:
        return float(global_step) / float(max(1, warmup_steps))
    progress = float(global_step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
    return float(min_lr_ratio + (1.0 - min_lr_ratio) * cosine_decay)


class GroupCosineWarmupLR(LRScheduler):
    """
    Per param group: ``lr = initial_lr * multiplier(step)`` with the same multiplier
    for all groups. ``initial_lr`` is read from each group every step (works with
    ``optimizer.add_param_group``). Hyperparameters are plain attributes so checkpoints
    pickle cleanly (no nested callables).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        num_training_steps: int,
        warmup_steps: int,
        min_lr_ratio: float,
        last_epoch: int = -1,
    ) -> None:
        self.num_training_steps = int(num_training_steps)
        self.warmup_steps = int(warmup_steps)
        self.min_lr_ratio = float(min_lr_ratio)
        super().__init__(optimizer, last_epoch)

    def get_lr(self) -> list[float]:
        _warn_get_lr_called_within_step(self)
        m = get_current_lr_multiplier(
            self.last_epoch,
            self.num_training_steps,
            self.warmup_steps,
            self.min_lr_ratio,
        )
        if self.last_epoch == self.warmup_steps or (
            self.last_epoch > self.warmup_steps and self.last_epoch % 100 == 0
        ):
            progress = float(self.last_epoch - self.warmup_steps) / float(
                max(1, self.num_training_steps - self.warmup_steps)
            )
            logger.debug(
                f"[Scheduler] Step {self.last_epoch}: cosine decay, progress={progress:.4f}, multiplier={m:.6f}"
            )
        out: list[float] = []
        for group in self.optimizer.param_groups:
            base = group["initial_lr"]
            if isinstance(base, torch.Tensor):
                out.append(float(m * base))
            else:
                out.append(m * float(base))
        return out


def create_cosine_scheduler(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    num_training_steps: int,
    warmup_steps: Optional[int] = None,
    min_lr_ratio: Optional[float] = None,
) -> GroupCosineWarmupLR:
    """Linear warmup → cosine decay; see :class:`GroupCosineWarmupLR`."""
    if warmup_steps is None:
        warmup_steps = max(config.min_warmup_steps, int(config.warmup_ratio * num_training_steps))
    if min_lr_ratio is None:
        min_lr_ratio = config.min_lr_ratio

    scheduler = GroupCosineWarmupLR(
        optimizer,
        num_training_steps=num_training_steps,
        warmup_steps=warmup_steps,
        min_lr_ratio=min_lr_ratio,
    )
    logger.info(
        f"Created cosine scheduler with {warmup_steps} warmup steps out of {num_training_steps} total steps, "
        f"min_lr_ratio={min_lr_ratio}"
    )
    return scheduler
