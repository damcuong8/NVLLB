"""Logging utilities."""

import logging
import sys
from pathlib import Path
from typing import Optional


def setup_logger(
    name: str = "train",
    log_file: Optional[str] = None,
    level: int = logging.INFO,
) -> logging.Logger:
    """Setup logger with file and console handlers."""
    logger = logging.getLogger(name)
    logger.setLevel(level)
    logger.handlers = []  # Clear existing handlers
    
    # Format
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        datefmt='%Y-%m-%d %H:%M:%S'
    )
    
    # Console handler
    console_handler = logging.StreamHandler(sys.stdout)
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File handler
    if log_file is not None:
        log_path = Path(log_file)
        log_path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger


def setup_wandb(config: dict, project: str, entity: Optional[str] = None, run_name: Optional[str] = None):
    """Setup Weights & Biases logging."""
    try:
        import wandb
        wandb.init(
            project=project,
            entity=entity,
            name=run_name,
            config=config,
        )
        return wandb
    except ImportError:
        print("wandb not installed. Skipping wandb logging.")
        return None


def log_metrics(
    logger: logging.Logger,
    metrics: dict,
    step: int,
    prefix: str = "train",
    wandb_logger=None,
):
    """Log metrics to logger and wandb."""
    # Format metrics string
    metrics_str = " | ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}" 
                               for k, v in metrics.items()])
    logger.info(f"[{prefix}] Step {step} | {metrics_str}")
    
    # Log to wandb
    if wandb_logger is not None:
        wandb_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
        wandb_metrics['step'] = step
        wandb_logger.log(wandb_metrics)
