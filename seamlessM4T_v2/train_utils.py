"""
Utility functions for training SeamlessM4T v2 with FSDP
"""

import os
import json
import logging
import random
import time
from pathlib import Path
from typing import Dict, List, Optional, Any, Callable, Tuple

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
    logger.info(f"Random seed set to {seed}")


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


def format_time(seconds: float) -> str:
    """Format seconds to human-readable time string"""
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = int(seconds % 60)
    
    if hours > 0:
        return f"{hours}h {minutes}m {secs}s"
    elif minutes > 0:
        return f"{minutes}m {secs}s"
    else:
        return f"{secs}s"


def count_parameters(model: torch.nn.Module) -> Dict[str, int]:
    """Count model parameters"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    
    return {
        "total": total_params,
        "trainable": trainable_params,
        "non_trainable": total_params - trainable_params,
        "total_millions": total_params / 1e6,
        "trainable_millions": trainable_params / 1e6,
    }


def get_gpu_memory_info() -> Dict[str, Any]:
    """Get GPU memory information"""
    if not torch.cuda.is_available():
        return {}
    
    info = {}
    for i in range(torch.cuda.device_count()):
        allocated = torch.cuda.memory_allocated(i) / 1024**3  # GB
        reserved = torch.cuda.memory_reserved(i) / 1024**3  # GB
        max_allocated = torch.cuda.max_memory_allocated(i) / 1024**3  # GB
        
        info[f"gpu_{i}"] = {
            "allocated_gb": allocated,
            "reserved_gb": reserved,
            "max_allocated_gb": max_allocated,
            "device_name": torch.cuda.get_device_name(i),
        }
    
    return info


def log_gpu_memory(prefix: str = ""):
    """Log GPU memory usage"""
    if not torch.cuda.is_available():
        return
    
    info = get_gpu_memory_info()
    for gpu_id, mem_info in info.items():
        logger.info(
            f"{prefix}{gpu_id}: {mem_info['allocated_gb']:.2f}GB allocated, "
            f"{mem_info['reserved_gb']:.2f}GB reserved"
        )


def log_batch_masks(batch: Dict[str, Any], stage: str, step_in_stage: int, rank: int, config: Any) -> None:
    """Log attention masks and token IDs for debugging."""
    if rank != 0:
        return

    debug_examples = max(1, int(getattr(config, "debug_mask_max_examples", 1)))
    debug_tokens = max(1, int(getattr(config, "debug_mask_max_tokens", 32)))

    mask_tensors = {
        "audio_attention_mask": batch.get("audio_attention_mask"),
        "text_pivot_attention_mask": batch.get("text_pivot_attention_mask"),
    }

    labels = batch.get("labels")
    if labels is not None:
        mask_tensors["labels_valid_mask"] = (labels != -100).int()

    for name, tensor in mask_tensors.items():
        if tensor is None:
            logger.info(f"[MASK][Stage {stage}][Step {step_in_stage}] {name}: <missing>")
            continue

        tensor_cpu = tensor.detach().to("cpu")
        tensor_float = tensor_cpu.float()
        mean_val = tensor_float.mean().item()
        sum_val = tensor_float.sum().item()
        logger.info(
            f"[MASK][Stage {stage}][Step {step_in_stage}] {name}: "
            f"shape={tuple(tensor_cpu.shape)}, dtype={tensor_cpu.dtype}, "
            f"mean={mean_val:.4f}, sum={sum_val:.0f}"
        )

        preview = tensor_cpu
        if preview.ndim == 1:
            preview = preview[:debug_tokens]
        elif preview.ndim >= 2:
            preview = preview[:debug_examples, :debug_tokens]
        logger.info(
            f"[MASK][Stage {stage}][Step {step_in_stage}] {name} preview "
            f"(first {debug_examples} samples, {debug_tokens} positions):\n{preview}"
        )

    token_tensors = {
        "text_input_pivot_ids": batch.get("text_input_pivot_ids"),
        "labels_input_ids": batch.get("labels_input_ids"),
        "labels": batch.get("labels"),
    }

    for name, tensor in token_tensors.items():
        if tensor is None:
            continue

        tensor_cpu = tensor.detach().to("cpu")
        preview = tensor_cpu
        if preview.ndim == 1:
            preview = preview[:debug_tokens]
        elif preview.ndim >= 2:
            preview = preview[:debug_examples, :debug_tokens]

        logger.info(
            f"[TOKENS][Stage {stage}][Step {step_in_stage}] {name}: shape={tuple(tensor_cpu.shape)}, "
            f"dtype={tensor_cpu.dtype}"
        )
        logger.info(
            f"[TOKENS][Stage {stage}][Step {step_in_stage}] {name} preview "
            f"(first {debug_examples} samples, {debug_tokens} positions):\n{preview}"
        )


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

        logits_cpu = audio_logits.detach().to("cpu")
        probs = torch.softmax(logits_cpu[sample_idx], dim=-1)

        valid_positions = torch.where(valid_mask)[0]
        num_tokens_to_show = min(3, len(valid_positions))
        for token_pos_idx in range(num_tokens_to_show):
            pos = valid_positions[token_pos_idx].item()
            token_probs = probs[pos]
            top_k = min(100, token_probs.size(0))
            top_probs, top_indices = torch.topk(token_probs, k=top_k)

            logger.info(
                f"[Step {step_in_stage}] Token position {pos} "
                f"(token {token_pos_idx + 1}/3) - Top {top_k} vocab:"
            )
            for rank_idx in range(top_k):
                vocab_id = top_indices[rank_idx].item()
                prob = top_probs[rank_idx].item()
                vocab_text = tokenizer.decode([vocab_id], skip_special_tokens=False)
                logger.info(f"    {rank_idx + 1:>3}. id={vocab_id:<6} p={prob:.6f} text={repr(vocab_text)}")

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
    metrics: Dict[str, float],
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
        wandb_key = f"eval/{dataset_tag}/{metric_name.replace('-', '_')}"
        eval_log_dict[wandb_key] = float(metric_value)
    eval_log_dict["eval/stage"] = stage
    eval_log_dict["eval/global_step"] = global_step
    wandb.log(eval_log_dict, step=global_step)


def run_periodic_evaluation_with_logging(
    run_evaluation_fn: Callable[..., Dict[str, float]],
    config: Any,
    stage: str,
    global_step: int,
    rank: int,
) -> None:
    """Run periodic evaluation over configured dataset paths and log metrics."""
    if rank != 0:
        return

    logger.info(f"\n{'='*70}")
    logger.info(f"Periodic evaluation at global step {global_step}")
    logger.info(f"{'='*70}")

    eval_paths = getattr(config, "eval_dataset_paths", None) or []
    if not eval_paths:
        logger.warning("No eval_dataset_paths configured, skipping periodic evaluation")
        return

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
        return

    for eval_path in eval_paths:
        metrics = run_evaluation_fn(
            eval_dataset_path=eval_path,
            beam_size=beam_size,
            max_samples=max_samples,
            stage=eval_stage,
        )
        dataset_tag = os.path.splitext(os.path.basename(eval_path))[0]
        log_eval_metrics(
            metrics=metrics,
            dataset_tag=dataset_tag,
            stage=stage,
            global_step=global_step,
            use_wandb=getattr(config, "use_wandb", False),
        )

class AverageMeter:
    """Computes and stores the average and current value"""
    
    def __init__(self, name: str = "metric"):
        self.name = name
        self.reset()
    
    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0
    
    def update(self, val: float, n: int = 1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count if self.count > 0 else 0
    
    def __str__(self):
        return f"{self.name}: {self.avg:.4f} (current: {self.val:.4f})"


class MetricsTracker:
    """Track multiple metrics during training"""
    
    def __init__(self, metric_names: List[str]):
        self.meters = {name: AverageMeter(name) for name in metric_names}
    
    def update(self, metrics: Dict[str, float], n: int = 1):
        for name, value in metrics.items():
            if name in self.meters:
                self.meters[name].update(value, n)
    
    def reset(self):
        for meter in self.meters.values():
            meter.reset()
    
    def get_averages(self) -> Dict[str, float]:
        return {name: meter.avg for name, meter in self.meters.items()}
    
    def get_current(self) -> Dict[str, float]:
        return {name: meter.val for name, meter in self.meters.items()}
    
    def __str__(self):
        return " | ".join(str(meter) for meter in self.meters.values())


def save_training_args(args: Any, output_dir: str):
    """Save training arguments to JSON file"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Convert dataclass to dict if needed
    if hasattr(args, '__dataclass_fields__'):
        args_dict = {k: v for k, v in vars(args).items()}
    else:
        args_dict = vars(args)
    
    # Save to JSON
    args_path = os.path.join(output_dir, "training_args.json")
    with open(args_path, "w") as f:
        json.dump(args_dict, f, indent=2, default=str)
    
    logger.info(f"Saved training arguments to {args_path}")


def load_training_args(output_dir: str) -> Dict[str, Any]:
    """Load training arguments from JSON file"""
    args_path = os.path.join(output_dir, "training_args.json")
    
    if not os.path.exists(args_path):
        raise FileNotFoundError(f"Training args not found at {args_path}")
    
    with open(args_path, "r") as f:
        args_dict = json.load(f)
    
    logger.info(f"Loaded training arguments from {args_path}")
    return args_dict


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


def cleanup_checkpoints(output_dir: str, keep_last_n: int = 3):
    """Remove old checkpoints, keeping only the last N"""
    if not os.path.exists(output_dir):
        return
    
    checkpoints = [
        d for d in os.listdir(output_dir)
        if d.startswith("checkpoint-") and os.path.isdir(os.path.join(output_dir, d))
    ]
    
    if len(checkpoints) <= keep_last_n:
        return
    
    # Sort by step number
    checkpoints.sort(key=lambda x: int(x.split("-")[1]))
    
    # Remove old checkpoints
    for checkpoint in checkpoints[:-keep_last_n]:
        checkpoint_path = os.path.join(output_dir, checkpoint)
        logger.info(f"Removing old checkpoint: {checkpoint_path}")
        import shutil
        shutil.rmtree(checkpoint_path)


def estimate_remaining_time(
    current_step: int,
    total_steps: int,
    elapsed_time: float,
) -> str:
    """Estimate remaining training time"""
    if current_step == 0:
        return "Unknown"
    
    time_per_step = elapsed_time / current_step
    remaining_steps = total_steps - current_step
    remaining_seconds = time_per_step * remaining_steps
    
    return format_time(remaining_seconds)


def get_learning_rate(optimizer: torch.optim.Optimizer) -> float:
    """Get current learning rate from optimizer"""
    return optimizer.param_groups[0]["lr"]


def verify_checkpoint(checkpoint_path: str) -> bool:
    """Verify that checkpoint can be loaded"""
    try:
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        required_keys = ["model", "optimizer", "scheduler", "epoch", "step"]
        for key in required_keys:
            if key not in checkpoint:
                logger.warning(f"Checkpoint missing key: {key}")
                return False
        
        logger.info(f"Checkpoint verified: {checkpoint_path}")
        logger.info(f"  Epoch: {checkpoint['epoch']}, Step: {checkpoint['step']}")
        return True
        
    except Exception as e:
        logger.error(f"Failed to verify checkpoint: {e}")
        return False


def print_training_summary(
    num_epochs: int,
    total_steps: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    world_size: int,
    model_params: Dict[str, int],
):
    """Print a summary of training configuration"""
    
    effective_batch_size = batch_size * gradient_accumulation_steps * world_size
    
    summary = f"""
    ╔═══════════════════════════════════════════════════════════════╗
    ║                   Training Configuration                      ║
    ╠═══════════════════════════════════════════════════════════════╣
    ║ Epochs:                    {num_epochs:>6}                         ║
    ║ Total Steps:               {total_steps:>6}                         ║
    ║ Batch Size (per device):   {batch_size:>6}                         ║
    ║ Gradient Accumulation:     {gradient_accumulation_steps:>6}                         ║
    ║ World Size (GPUs):         {world_size:>6}                         ║
    ║ Effective Batch Size:      {effective_batch_size:>6}                         ║
    ╠═══════════════════════════════════════════════════════════════╣
    ║ Total Parameters:          {model_params['total_millions']:>6.2f}M                      ║
    ║ Trainable Parameters:      {model_params['trainable_millions']:>6.2f}M                      ║
    ╚═══════════════════════════════════════════════════════════════╝
    """
    
    print(summary)


class ProgressTracker:
    """Track training progress with ETA"""
    
    def __init__(self, total_steps: int):
        self.total_steps = total_steps
        self.start_time = None
        self.current_step = 0
    
    def start(self):
        import time
        self.start_time = time.time()
        self.current_step = 0
    
    def update(self, step: int):
        self.current_step = step
    
    def get_progress(self) -> Dict[str, Any]:
        if self.start_time is None:
            return {}
        
        import time
        elapsed = time.time() - self.start_time
        progress_pct = (self.current_step / self.total_steps) * 100
        
        eta = estimate_remaining_time(self.current_step, self.total_steps, elapsed)
        
        return {
            "step": self.current_step,
            "total_steps": self.total_steps,
            "progress_pct": progress_pct,
            "elapsed": format_time(elapsed),
            "eta": eta,
        }
    
    def __str__(self):
        progress = self.get_progress()
        if not progress:
            return "Not started"
        
        return (
            f"Step {progress['step']}/{progress['total_steps']} "
            f"({progress['progress_pct']:.1f}%) | "
            f"Elapsed: {progress['elapsed']} | "
            f"ETA: {progress['eta']}"
        )


def create_run_name(config: Any) -> str:
    """Create a descriptive run name for wandb"""
    import datetime
    
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    
    # Extract key config values
    lr = getattr(config, 'learning_rate', 'unknown')
    bs = getattr(config, 'per_device_train_batch_size', 'unknown')
    strategy = getattr(config, 'sharding_strategy', 'unknown')
    
    return f"seamlessm4t_lr{lr}_bs{bs}_{strategy}_{timestamp}"


def log_system_info():
    """Log system information"""
    import platform
    import sys
    
    logger.info("=" * 60)
    logger.info("System Information:")
    logger.info(f"  Python version: {sys.version}")
    logger.info(f"  Platform: {platform.platform()}")
    logger.info(f"  PyTorch version: {torch.__version__}")
    
    if torch.cuda.is_available():
        logger.info(f"  CUDA version: {torch.version.cuda}")
        logger.info(f"  CUDNN version: {torch.backends.cudnn.version()}")
        logger.info(f"  Number of GPUs: {torch.cuda.device_count()}")
        
        for i in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(i)
            logger.info(f"  GPU {i}: {props.name}")
            logger.info(f"    Memory: {props.total_memory / 1024**3:.2f} GB")
            logger.info(f"    Compute Capability: {props.major}.{props.minor}")
    else:
        logger.info("  CUDA: Not available")
    
    logger.info("=" * 60)


def check_disk_space(path: str = ".", min_gb: float = 10.0) -> bool:
    """Check if there's enough disk space"""
    import shutil
    
    stat = shutil.disk_usage(path)
    free_gb = stat.free / (1024**3)
    
    logger.info(f"Disk space: {free_gb:.2f} GB free")
    
    if free_gb < min_gb:
        logger.warning(f"Low disk space! Only {free_gb:.2f} GB available (minimum: {min_gb} GB)")
        return False
    
    return True


if __name__ == "__main__":
    # Test utilities
    print("Testing utility functions...")
    
    # Test time formatting
    print(f"Time formatting: {format_time(3665)}")
    
    # Test average meter
    meter = AverageMeter("loss")
    meter.update(2.5)
    meter.update(2.3)
    meter.update(2.1)
    print(meter)
    
    # Test metrics tracker
    tracker = MetricsTracker(["loss", "accuracy"])
    tracker.update({"loss": 2.5, "accuracy": 0.85})
    tracker.update({"loss": 2.3, "accuracy": 0.87})
    print(tracker)
    
    # Test GPU info
    if torch.cuda.is_available():
        print("\nGPU Memory Info:")
        info = get_gpu_memory_info()
        for gpu, mem in info.items():
            print(f"{gpu}: {mem}")
    
    # Test system info
    log_system_info()
    
    print("\n✅ All utility functions working!")

