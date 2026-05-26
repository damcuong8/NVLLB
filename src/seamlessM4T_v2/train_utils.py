"""
Utility functions for training SeamlessM4T v2 with FSDP
"""

import os
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable, Tuple, Union

import numpy as np
import torch

logger = logging.getLogger(__name__)


def load_env_file(env_path: str = "./key.env") -> Dict[str, str]:
    """
    Load environment variables from a .env file

    Args:
        env_path: Path to the .env file

    Returns:
        Dictionary of environment variables
    """
    env_vars: Dict[str, str] = {}
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#"):
                    key, value = line.split("=", 1)
                    env_vars[key] = value.strip('"')
                    os.environ[key] = value.strip('"')
        logger.info(f"Loaded environment variables from {env_path}")
    else:
        logger.warning(f"Environment file not found: {env_path}")
    return env_vars


def setup_logging(output_dir: str = "./output") -> logging.Logger:
    """
    Setup logging to both console and file.

    Args:
        output_dir: Directory to save log file
    """
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "training.log")

    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    root_logger.handlers = []

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_file, mode="a", encoding="utf-8")
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S",
    )
    file_handler.setFormatter(file_formatter)
    root_logger.addHandler(file_handler)
    logger.info(f"Logging to file: {log_file}")

    return root_logger


def set_seed(seed: int) -> None:
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    logger.info(f"Random seed set to {seed}")


def seed_worker(worker_id: int) -> None:
    """Ensure each DataLoader worker has deterministic RNG state."""
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def init_wandb_if_enabled(config: Any) -> None:
    """
    Initialize Weights & Biases when ``config.use_wandb`` is true.
    Call after environment variables (e.g. WANDB_API_KEY) are loaded.
    """
    if not getattr(config, "use_wandb", False):
        return
    import wandb

    wandb_api_key = os.getenv("WANDB_API_KEY")
    if wandb_api_key:
        logger.info("WANDB_API_KEY found in environment - wandb will authenticate automatically")
    else:
        logger.warning("WANDB_API_KEY not found in environment variables")

    wandb.init(
        project=config.wandb_project,
        name=config.wandb_run_name,
        config=vars(config),
    )
    logger.info(f"Initialized wandb project: {config.wandb_project}")


def finish_wandb_if_enabled(config: Any) -> None:
    """End the Weights & Biases run when ``config.use_wandb`` is true."""
    if not getattr(config, "use_wandb", False):
        return
    import wandb

    wandb.finish()



def log_sample_predictions(
    batch: Dict[str, Any], audio_logits: torch.Tensor, step_in_stage: int, processor: Any
) -> None:
    """Log reference vs predicted tokens and top vocab stats for one sample."""
    try:
        tokenizer = getattr(processor, "tokenizer", None)
        if tokenizer is None:
            raise AttributeError("Processor tokenizer is not available")

        labels = batch.get("labels")
        if labels is None:
            logger.debug("No labels in batch; skipping sample prediction logging")
            return

        labels_cpu = labels.detach().to("cpu")
        preds_cpu = audio_logits.detach().argmax(dim=-1).to("cpu")

        if labels_cpu.size(0) == 0:
            return

        sample_idx = 0
        label_sample = labels_cpu[sample_idx]
        valid_mask = label_sample != -100
        if not valid_mask.any():
            logger.debug("No valid tokens in sample for logging")
            return

        reference_token_ids = label_sample[valid_mask].tolist()
        predicted_token_ids = preds_cpu[sample_idx][valid_mask].tolist()

        reference_text = tokenizer.decode(reference_token_ids, skip_special_tokens=False)
        predicted_text = tokenizer.decode(predicted_token_ids, skip_special_tokens=False)

        logger.info(f"[Step {step_in_stage}] Reference tokens: {reference_token_ids}")
        logger.info(f"[Step {step_in_stage}] Reference text: {reference_text}")
        logger.info(f"[Step {step_in_stage}] Predicted tokens: {predicted_token_ids}")
        logger.info(f"[Step {step_in_stage}] Predicted text: {predicted_text}")

    except Exception as debug_error:
        logger.warning(f"Failed to log reference/predicted tokens: {debug_error}")


def log_training_metrics(
    metrics: Dict[str, float],
    stage: str,
    step_in_stage: int,
    global_step: int,
    scheduler: Any,
    rank: int,
    use_wandb: bool,
) -> None:
    """Log training metrics to logger and optionally wandb."""
    if rank != 0:
        return

    current_lr = scheduler.get_last_lr()[0] if hasattr(scheduler, "get_last_lr") else None
    log_msg = (
        f"Stage {stage} | Step {step_in_stage} (Global: {global_step}) | "
        f"Loss: {metrics['loss']:.4f} | CE: {metrics['ce_loss']:.4f} | "
        f"Token KD: {metrics['token_kd_loss']:.4f} (α={metrics['token_kd_alpha']:.3f}) | "
        f"Encoder KD: {metrics['encoder_kd_loss']:.4f} (α={metrics['encoder_kd_alpha']:.3f})"
    )
    if current_lr is not None:
        log_msg += f" | LR: {current_lr:.2e}"
    logger.info(log_msg)

    if use_wandb:
        import wandb

        log_dict = {
            "train/loss": metrics["loss"],
            "train/ce_loss": metrics["ce_loss"],
            "train/token_kd_loss": metrics["token_kd_loss"],
            "train/encoder_kd_loss": metrics["encoder_kd_loss"],
            "train/token_kd_alpha": metrics["token_kd_alpha"],
            "train/encoder_kd_alpha": metrics["encoder_kd_alpha"],
            "train/stage": stage,
            "train/step_in_stage": step_in_stage,
            "train/global_step": global_step,
        }
        # Pass through optional dynamic KD stats from trainer (already named as kd/*).
        dynamic_kd_stats = metrics.get("dynamic_kd_stats", {})
        if isinstance(dynamic_kd_stats, dict):
            for key, value in dynamic_kd_stats.items():
                if isinstance(value, (int, float)):
                    log_dict[key] = float(value)
        if current_lr is not None:
            log_dict["train/learning_rate"] = current_lr
        wandb.log(log_dict, step=global_step)


def build_periodic_train_metrics(
    total_loss: float,
    total_ce_loss: float,
    total_token_kd_loss: float,
    total_encoder_kd_loss: float,
    total_valid_tokens_log: int,
    loss_dict: Dict[str, float],
    logging_steps: int,
    num_steps: int,
    step_in_stage: int,
    last_log_time: float,
) -> Tuple[Dict[str, float], float]:
    """Build averaged periodic training metrics and return the current time."""
    current_time = time.time()
    elapsed = current_time - last_log_time
    steps_per_sec = logging_steps / elapsed if elapsed > 0 else 0.0

    remaining_steps = num_steps - step_in_stage
    eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
    eta_str = f"{int(eta_seconds // 60)}m{int(eta_seconds % 60)}s"

    avg_metrics = {
        "loss": total_loss / max(total_valid_tokens_log, 1),
        "ce_loss": total_ce_loss / max(total_valid_tokens_log, 1),
        "token_kd_loss": total_token_kd_loss / max(total_valid_tokens_log, 1),
        "encoder_kd_loss": total_encoder_kd_loss / max(total_valid_tokens_log, 1),
        "token_kd_alpha": loss_dict["token_kd_alpha"],
        "encoder_kd_alpha": loss_dict["encoder_kd_alpha"],
        "steps_per_sec": steps_per_sec,
        "eta_str": eta_str,
    }
    dynamic_kd_stats = loss_dict.get("dynamic_kd_stats", {})
    if isinstance(dynamic_kd_stats, dict):
        avg_metrics["dynamic_kd_stats"] = dynamic_kd_stats
    return avg_metrics, current_time


def log_checkpoint_reason(
    rank: int,
    is_epoch_boundary: bool,
    current_epoch: int,
    step_in_stage: int,
    num_steps: int,
    stage: str,
    global_step: int,
) -> None:
    """Log the checkpoint is saved."""
    if rank != 0:
        return

    if is_epoch_boundary:
        logger.info(f"💾 Saving checkpoint at end of epoch {current_epoch} (global_step={global_step})")
    elif step_in_stage == num_steps:
        logger.info(f"💾 Saving checkpoint at end of stage {stage} (global_step={global_step})")
    else:
        logger.info(f"💾 Saving checkpoint at save_steps boundary (global_step={global_step})")


def log_model_info_before_checkpoint(model: torch.nn.Module, stage: str, step_in_stage: int, rank: int) -> None:
    """Log trainable parameters and key model state dict keys before saving checkpoint."""
    if rank != 0:
        return

    try:
        total_params = sum(p.numel() for p in model.parameters())
        trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        non_trainable_params = total_params - trainable_params

        logger.info(f"\n{'='*70}")
        logger.info(f"📊 MODEL INFO BEFORE CHECKPOINT (Stage {stage}, Step {step_in_stage})")
        logger.info(f"{'='*70}")
        logger.info(f"Total parameters:      {total_params:,} ({total_params/1e6:.2f}M)")
        logger.info(f"Trainable parameters:   {trainable_params:,} ({trainable_params/1e6:.2f}M)")
        logger.info(f"Non-trainable params:   {non_trainable_params:,} ({non_trainable_params/1e6:.2f}M)")
        logger.info(f"Trainable ratio:       {100*trainable_params/total_params:.2f}%")

        try:
            from torch.distributed.fsdp import FSDP

            if isinstance(model, FSDP):
                named_params = dict(model.named_parameters())
                named_buffers = dict(model.named_buffers())
                state_dict = {**named_params, **named_buffers}
            else:
                state_dict = model.state_dict()
        except (ImportError, AttributeError):
            named_params = dict(model.named_parameters())
            named_buffers = dict(model.named_buffers())
            state_dict = {**named_params, **named_buffers}

        key_groups: Dict[str, List[str]] = {}
        for key in sorted(state_dict.keys()):
            component = key.split(".")[0] if "." in key else "root"
            if component not in key_groups:
                key_groups[component] = []
            key_groups[component].append(key)

        logger.info(f"\n🔑 Model State Dict Keys ({len(state_dict)} total keys):")
        for component in sorted(key_groups.keys()):
            keys = key_groups[component]
            logger.info(f"  [{component}]: {len(keys)} keys")
            if len(keys) > 0:
                num_examples = min(5, len(keys))
                for key in keys[:num_examples]:
                    tensor = state_dict[key]
                    if isinstance(tensor, torch.Tensor):
                        shape_str = str(tuple(tensor.shape))
                        dtype_str = str(tensor.dtype)
                        logger.info(f"    - {key}: shape={shape_str}, dtype={dtype_str}")
                    else:
                        logger.info(f"    - {key}: {type(tensor).__name__}")
                if len(keys) > num_examples:
                    logger.info(f"    ... and {len(keys) - num_examples} more keys")

        important_components = ["speech_encoder", "text_decoder", "lm_head", "text_encoder"]
        logger.info(f"\n🎯 Important Component Keys:")
        for comp in important_components:
            if comp in key_groups:
                comp_keys = key_groups[comp]
                comp_params = 0
                for key in comp_keys:
                    tensor = state_dict[key]
                    if isinstance(tensor, torch.Tensor):
                        comp_params += tensor.numel()
                logger.info(f"  [{comp}]: {len(comp_keys)} keys, {comp_params:,} params ({comp_params/1e6:.2f}M)")

        logger.info(f"{'='*70}\n")

    except Exception as e:
        logger.warning(f"Failed to log model info before checkpoint: {e}")


def log_eval_metrics(
    metrics: Dict[str, Union[float, Dict[str, float]]],
    dataset_tag: str,
    stage: str,
    global_step: int,
    use_wandb: bool,
) -> None:
    """Log evaluation metrics to wandb if enabled."""
    if not use_wandb or not metrics:
        return

    import wandb

    eval_log_dict = {}
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, dict):
            group_tag = metric_name
            for sub_metric_name, sub_metric_value in metric_value.items():
                wandb_key = f"eval/{dataset_tag}/{group_tag}/{sub_metric_name.replace('-', '_')}"
                eval_log_dict[wandb_key] = float(sub_metric_value)
        else:
            wandb_key = f"eval/{dataset_tag}/{metric_name.replace('-', '_')}"
            eval_log_dict[wandb_key] = float(metric_value)
    eval_log_dict["eval/stage"] = stage
    eval_log_dict["eval/global_step"] = global_step
    wandb.log(eval_log_dict, step=global_step)


def run_periodic_evaluation_with_logging(
    run_evaluation_fn: Callable[..., Dict[str, Union[float, Dict[str, float]]]],
    config: Any,
    stage: str,
    global_step: int,
    rank: int,
) -> Dict[str, float]:
    """Run periodic evaluation over configured dataset paths and log metrics."""
    if rank != 0:
        return {}

    logger.info(f"\n{'='*70}")
    logger.info(f"Periodic evaluation at global step {global_step}")
    logger.info(f"{'='*70}")

    eval_paths = getattr(config, "eval_dataset_paths", None) or []
    if not eval_paths:
        logger.warning("No eval_dataset_paths configured, skipping periodic evaluation")
        return {}

    combine_paths = getattr(config, "eval_combine_paths", True)
    eval_stage = f"{stage}_step{global_step}"
    beam_size = config.eval_beam_size
    max_samples = config.eval_max_samples_periodic

    if combine_paths:
        metrics = run_evaluation_fn(
            eval_dataset_path=eval_paths,
            beam_size=beam_size,
            max_samples=max_samples,
            stage=eval_stage,
        )
        dataset_tag = f"combined_{len(eval_paths)}files"
        log_eval_metrics(
            metrics=metrics,
            dataset_tag=dataset_tag,
            stage=stage,
            global_step=global_step,
            use_wandb=getattr(config, "use_wandb", False),
        )
        return {k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))}

    aggregated: Dict[str, list[float]] = {}
    for eval_path in eval_paths:
        metrics = run_evaluation_fn(
            eval_dataset_path=eval_path,
            beam_size=beam_size,
            max_samples=max_samples,
            stage=eval_stage,
        )
        if isinstance(eval_path, list):
            dataset_tag = f"grouped_{len(eval_path)}files"
        else:
            dataset_tag = os.path.splitext(os.path.basename(eval_path))[0]
        log_eval_metrics(
            metrics=metrics,
            dataset_tag=dataset_tag,
            stage=stage,
            global_step=global_step,
            use_wandb=getattr(config, "use_wandb", False),
        )
        for k, v in metrics.items():
            if isinstance(v, (int, float)):
                aggregated.setdefault(k, []).append(float(v))

    if not aggregated:
        return {}
    return {k: sum(vals) / len(vals) for k, vals in aggregated.items()}


def find_latest_checkpoint(output_dir: str) -> Optional[str]:
    """Find the latest checkpoint in output directory"""
    if not os.path.exists(output_dir):
        return None
    
    checkpoints = [
        d for d in os.listdir(output_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
    ]
    
    if not checkpoints:
        return None
    
    # Sort by step number
    checkpoints.sort(key=lambda x: int(x.split("-")[1]))
    latest = os.path.join(output_dir, checkpoints[-1])
    
    logger.info(f"Found latest checkpoint: {latest}")
    return latest


