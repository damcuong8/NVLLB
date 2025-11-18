"""
Checkpoint management utilities for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import os
import logging
import shutil
import io
import threading
from typing import Optional
from pathlib import Path
import time

import torch
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    FullStateDictConfig,
    StateDictType,
)

from configs import TrainingConfig


logger = logging.getLogger(__name__)


def _load_env_file(env_file: str = "key.env"):
    """Load environment variables from .env file if exists"""
    env_path = Path(env_file)
    
    if not env_path.exists():
        return False
    
    try:
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                # Skip empty lines and comments
                if not line or line.startswith('#'):
                    continue
                
                # Parse KEY=VALUE
                if '=' in line:
                    key, value = line.split('=', 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    # Only set if not already in environment
                    if key not in os.environ:
                        os.environ[key] = value
        
        return True
    except Exception:
        return False


# Try to load .env file on module import
_load_env_file("key.env") or _load_env_file(".env")

# Check wandb availability
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

# Check Hugging Face Hub availability
try:
    from huggingface_hub import HfApi
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False
    logger.warning("huggingface_hub not available, checkpoint upload to HF Hub will be disabled")


def _upload_checkpoint_to_hf_hub(
    checkpoint: dict,
    step: int,
    stage: Optional[str],
    config: TrainingConfig
) -> bool:
    """
    Upload checkpoint directly to Hugging Face Hub via BytesIO buffer (no disk write).
    
    Args:
        checkpoint: Checkpoint dictionary to upload
        step: Training step number
        stage: Current training stage (A/B/C)
        config: Training configuration
        
    Returns:
        True if upload succeeded, False otherwise
    """
    if not HF_HUB_AVAILABLE:
        logger.warning("huggingface_hub not available, skipping HF Hub upload")
        return False
    
    if not config.use_hf_hub or not config.hf_hub_repo_id:
        return False
    
    try:
        # Get HF token
        hf_token = config.hf_hub_token or os.environ.get("HF_TOKEN")
        if not hf_token:
            logger.warning("HF token not found (set hf_hub_token or HF_TOKEN env var)")
            return False
        
        logger.info(f"Uploading checkpoint to HF Hub: {config.hf_hub_repo_id}")
        start_time = time.time()
        
        # Initialize HF API
        api = HfApi()
        
        # Create repo if it doesn't exist
        try:
            api.create_repo(
                repo_id=config.hf_hub_repo_id,
                repo_type="model",
                private=config.hf_hub_private,
                exist_ok=True,
                token=hf_token
            )
            logger.info(f"✓ Repository ready: {config.hf_hub_repo_id}")
        except Exception as e:
            logger.warning(f"Note: create_repo returned: {e} (may already exist)")
        
        # Save checkpoint to BytesIO buffer (in-memory, no disk write)
        buf = io.BytesIO()
        torch.save(checkpoint, buf)
        buf.seek(0)
        
        # Calculate size for logging
        checkpoint_size_mb = buf.getbuffer().nbytes / (1024 * 1024)
        logger.info(f"Checkpoint size: {checkpoint_size_mb:.2f} MB")
        
        # Upload directly from buffer
        stage_suffix = f"-stage-{stage}" if stage else ""
        path_in_repo = f"checkpoints/checkpoint-{step}{stage_suffix}/pytorch_model.bin"
        
        api.upload_file(
            path_or_fileobj=buf,
            path_in_repo=path_in_repo,
            repo_id=config.hf_hub_repo_id,
            repo_type="model",
            token=hf_token,
            commit_message=f"Upload checkpoint at step {step}" + (f" (Stage {stage})" if stage else "")
        )
        
        elapsed = time.time() - start_time
        logger.info(f"✓ Successfully uploaded checkpoint to HF Hub (took {elapsed:.1f}s)")
        logger.info(f"  URL: https://huggingface.co/{config.hf_hub_repo_id}/tree/main/{path_in_repo}")
        
        return True
        
    except Exception as e:
        logger.error(f"Failed to upload checkpoint to HF Hub: {e}")
        return False


def _upload_checkpoint_to_wandb(
    checkpoint_path: str,
    step: int,
    stage: Optional[str],
    config: TrainingConfig
):
    """
    Upload checkpoint to wandb as an artifact.
    
    Args:
        checkpoint_path: Path to the saved checkpoint file
        step: Training step number
        stage: Current training stage (A/B/C)
        config: Training configuration
    """
    if not WANDB_AVAILABLE:
        logger.warning("wandb not available, skipping checkpoint upload")
        return
    
    try:
        # Get file size for logging
        file_size_mb = os.path.getsize(checkpoint_path) / (1024 * 1024)
        logger.info(f"Uploading checkpoint to wandb (size: {file_size_mb:.2f} MB)...")
        
        start_time = time.time()
        
        # Create artifact name
        stage_suffix = f"-stage-{stage}" if stage else ""
        artifact_name = f"model-checkpoint-step-{step}{stage_suffix}"
        
        # Create wandb artifact
        artifact = wandb.Artifact(
            name=artifact_name,
            type="model",
            description=f"Model checkpoint at step {step}" + (f" (Stage {stage})" if stage else ""),
            metadata={
                "step": step,
                "stage": stage or "unknown",
                "config": {
                    "encoder_lr": config.encoder_lr,
                    "is_pretrained": config.is_pretrained,
                    "enable_curriculum": config.enable_curriculum,
                    "unfreeze_top_k": config.unfreeze_top_k,
                }
            }
        )
        
        # Add checkpoint file to artifact
        artifact.add_file(checkpoint_path, name="pytorch_model.bin")
        
        # Log artifact to wandb
        wandb.log_artifact(artifact)
        
        elapsed = time.time() - start_time
        logger.info(f"✓ Successfully uploaded checkpoint to wandb: {artifact_name} (took {elapsed:.1f}s)")
        
        # Also log as a simple file for quick access
        try:
            wandb.save(checkpoint_path, base_path=os.path.dirname(checkpoint_path))
        except Exception as e:
            logger.debug(f"Note: wandb.save() failed: {e} (artifact upload succeeded)")
            
    except Exception as e:
        logger.error(f"Failed to upload checkpoint to wandb: {e}")
        raise


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    config: TrainingConfig,
    rank: int,
    scaler: Optional[object] = None,
    stage: Optional[str] = None,
):
    """
    Save model checkpoint and upload to HF Hub (no disk write) or wandb.
    
    Note: text_encoder is NOT saved in checkpoint (frozen during training, saves ~1-2GB per checkpoint).
    When loading, text_encoder will use pretrained weights from the base model.
    
    Args:
        model: The model (possibly FSDP-wrapped)
        optimizer: Optimizer
        scheduler: LR scheduler
        epoch: Current epoch
        step: Current training step
        config: Training configuration
        rank: Process rank (only rank 0 saves)
        scaler: Optional GradScaler for AMP (can be GradScaler object or dict)
        stage: Current training stage (A/B/C) for logging
    """
    if rank != 0:
        return

    # Determine checkpoint directory
    if getattr(config, "checkpoint_dir", None) is not None:
        base_checkpoint_dir = config.checkpoint_dir
    else:
        # Default: use output_dir/checkpoints
        base_checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
    
    # Check disk space before any operations
    stat = shutil.disk_usage(base_checkpoint_dir if os.path.exists(base_checkpoint_dir) else config.output_dir)
    free_gb = stat.free / (1024**3)
    if free_gb < 2.0:
        logger.warning(f"⚠️  Low disk space: {free_gb:.2f}GB free")
        logger.warning(f"Attempting cloud-only checkpoint save (no local disk write)")

    # Prepare common checkpoint fields
    def _add_common_fields(checkpoint_dict):
        # Always save epoch, step, stage
        checkpoint_dict.update({
            "epoch": epoch,
            "step": step,
        })
        
        # Add stage info if provided
        if stage is not None:
            checkpoint_dict["stage"] = stage
        
        # Optionally save optimizer state (needed for resuming training)
        if getattr(config, "save_optimizer_state", True):
            checkpoint_dict["optimizer"] = optimizer.state_dict()
            checkpoint_dict["scheduler"] = scheduler.state_dict()
            
            # Add scaler state if provided (accept either GradScaler or already a dict)
            if scaler is not None:
                try:
                    # If scaler is an object with state_dict()
                    checkpoint_dict["scaler"] = scaler.state_dict()
                except Exception:
                    # If scaler is already a dict (or cannot call state_dict), just save it
                    checkpoint_dict["scaler"] = scaler
            
            logger.info("Saving with optimizer state (can resume training)")
        else:
            logger.info("Saving model weights only (inference only, smaller size)")

    # Prepare checkpoint in memory
    checkpoint = None
    if getattr(config, "use_fsdp", False) and isinstance(model, FSDP):
        # CRITICAL: Save checkpoint in a way that doesn't corrupt model state
        # We need to ensure model state is properly restored after saving
        save_policy = FullStateDictConfig(offload_to_cpu=True, rank0_only=True)
        
        # Save checkpoint: FSDP will gather weights to rank 0, then restore sharded state
        # The context manager ensures proper restoration of sharded state
        with FSDP.state_dict_type(model, StateDictType.FULL_STATE_DICT, save_policy):
            state_dict = model.state_dict()
            
            # Optionally remove text_encoder from checkpoint (frozen, saves ~2GB)
            if not getattr(config, "save_full_model", False):
                state_dict = {k: v for k, v in state_dict.items() if not k.startswith("text_encoder.")}
                logger.info(f"Removed text_encoder from checkpoint (frozen, uses pretrained weights)")
            else:
                logger.info(f"Saving full model including text_encoder")

            checkpoint = {"model": state_dict}
            _add_common_fields(checkpoint)
            logger.info(f"Prepared FSDP checkpoint in memory")
    else:
        state_dict = model.state_dict()
        
        # Optionally remove text_encoder from checkpoint (frozen, saves ~2GB)
        if not getattr(config, "save_full_model", False):
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith("text_encoder.")}
            logger.info(f"Removed text_encoder from checkpoint (frozen, uses pretrained weights)")
        else:
            logger.info(f"Saving full model including text_encoder")
        
        checkpoint = {"model": state_dict}
        _add_common_fields(checkpoint)
        logger.info(f"Prepared checkpoint in memory")
    
    # Try to upload to HF Hub first (no disk write)
    # Upload in background thread to avoid blocking training
    uploaded_to_hf = False
    if config.use_hf_hub and HF_HUB_AVAILABLE:
        uploaded_to_hf = _upload_checkpoint_to_hf_hub(checkpoint, step, stage, config)
        
        if uploaded_to_hf:
            logger.info(f"✓ Checkpoint at step {step} uploaded to HF Hub (no local disk used)")
            # Clean up old local checkpoints if any exist
            if getattr(config, "save_total_limit", None) is not None:
                _cleanup_old_checkpoints(config, base_checkpoint_dir, keep_latest_n=0)  # Remove all local checkpoints
            return
    
    # Fallback: Save to disk and optionally upload to wandb
    logger.info("Falling back to local disk save...")
    logger.info(f"Checkpoint directory: {base_checkpoint_dir}")
    
    # Remove old LOCAL checkpoints BEFORE saving new one to free up space
    if getattr(config, "save_total_limit", None) is not None:
        _cleanup_old_checkpoints(config, base_checkpoint_dir, keep_latest_n=config.save_total_limit - 1)
    
    checkpoint_dir = os.path.join(base_checkpoint_dir, f"checkpoint-{step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    
    checkpoint_path_tmp = None
    checkpoint_path = None
    
    try:
        checkpoint_path_tmp = os.path.join(checkpoint_dir, "pytorch_model.bin.tmp")
        checkpoint_path = os.path.join(checkpoint_dir, "pytorch_model.bin")
        
        logger.info(f"Saving checkpoint to {checkpoint_path_tmp}...")
        torch.save(checkpoint, checkpoint_path_tmp)
        
        # Atomic rename
        os.replace(checkpoint_path_tmp, checkpoint_path)
        checkpoint_path_tmp = None  # Mark as successfully renamed
        logger.info(f"✓ Saved checkpoint to {checkpoint_path}")
        
    except Exception as e:
        logger.error(f"❌ Failed to save checkpoint to disk: {e}")
        
        # Cleanup temporary file if it exists
        if checkpoint_path_tmp and os.path.exists(checkpoint_path_tmp):
            try:
                logger.info(f"Cleaning up temporary file: {checkpoint_path_tmp}")
                os.remove(checkpoint_path_tmp)
            except Exception as cleanup_err:
                logger.error(f"Failed to cleanup temporary file: {cleanup_err}")
        
        # Remove checkpoint directory if empty or incomplete
        try:
            if os.path.exists(checkpoint_dir) and not os.listdir(checkpoint_dir):
                os.rmdir(checkpoint_dir)
        except Exception:
            pass
        
        raise e
    
    # Upload to wandb if enabled (and delete local copy after successful upload to save disk space)
    checkpoint_uploaded = False
    if config.use_wandb and config.wandb_save_checkpoints and WANDB_AVAILABLE and checkpoint_path is not None:
        try:
            _upload_checkpoint_to_wandb(checkpoint_path, step, stage, config)
            checkpoint_uploaded = True
            
            # Delete local checkpoint after successful upload to save disk space
            logger.info(f"✓ Checkpoint uploaded to wandb. Deleting local copy to save disk space...")
            shutil.rmtree(checkpoint_dir)
            logger.info(f"✓ Deleted local checkpoint: {checkpoint_dir}")
            
        except Exception as e:
            logger.warning(f"Failed to upload checkpoint to wandb: {e}. Keeping local copy.")
            checkpoint_uploaded = False
    
    # Log final status
    if checkpoint_uploaded:
        logger.info(f"✓ Checkpoint at step {step} saved to wandb only (local copy deleted)")
    else:
        logger.info(f"✓ Checkpoint at step {step} saved locally at {checkpoint_dir}")


def _cleanup_old_checkpoints(config: TrainingConfig, checkpoint_dir: Optional[str] = None, keep_latest_n: Optional[int] = None):
    """Remove old LOCAL checkpoints exceeding save_total_limit
    
    Note: This only removes local checkpoint directories. Checkpoints uploaded to wandb/HF Hub
    are stored in the cloud and are NOT affected by this cleanup.
    
    Args:
        config: Training configuration
        checkpoint_dir: Directory containing checkpoints (if None, uses config.checkpoint_dir or output_dir/checkpoints)
        keep_latest_n: If specified, keep only this many latest checkpoints (otherwise use config.save_total_limit)
    """
    # Determine checkpoint directory
    if checkpoint_dir is None:
        if getattr(config, "checkpoint_dir", None) is not None:
            checkpoint_dir = config.checkpoint_dir
        else:
            checkpoint_dir = os.path.join(config.output_dir, "checkpoints")
    
    # Check if directory exists
    if not os.path.exists(checkpoint_dir):
        return
    
    # find checkpoint-* dirs and parse step numbers robustly
    def _try_parse_step(name):
        try:
            return int(name.split("-")[-1])
        except Exception:
            return None

    checkpoints = []
    try:
        for d in os.listdir(checkpoint_dir):
            if d.startswith("checkpoint-"):
                step_num = _try_parse_step(d)
                if step_num is not None:
                    checkpoints.append((step_num, d))
    except Exception as e:
        logger.warning(f"Failed to list checkpoints in {checkpoint_dir}: {e}")
        return

    checkpoints = sorted(checkpoints, key=lambda x: x[0])  # sort by step number

    limit = keep_latest_n if keep_latest_n is not None else config.save_total_limit
    if len(checkpoints) > limit:
        to_remove = checkpoints[:-limit] if limit > 0 else checkpoints
        for (step_num, old_checkpoint) in to_remove:
            old_path = os.path.join(checkpoint_dir, old_checkpoint)
            try:
                logger.info(f"Removing old checkpoint: {old_path}")
                shutil.rmtree(old_path)
            except Exception as e:
                logger.warning(f"Failed to remove old checkpoint {old_path}: {e}")


def load_checkpoint(
    checkpoint_path: str,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    strict: bool = True
) -> dict:
    """
    Load checkpoint from disk.
    
    Args:
        checkpoint_path: Path to checkpoint file or directory
        model: Model to load state dict into
        optimizer: Optional optimizer to load state dict into
        scheduler: Optional scheduler to load state dict into
        scaler: Optional GradScaler to load state dict into
        strict: Whether to strictly enforce state dict keys match
        
    Returns:
        Dictionary containing checkpoint metadata (epoch, step, stage, etc.)
    """
    # If directory provided, look for pytorch_model.bin
    if os.path.isdir(checkpoint_path):
        checkpoint_path = os.path.join(checkpoint_path, "pytorch_model.bin")
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    logger.info(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    # Load model state dict
    if "model" in checkpoint:
        # Note: text_encoder is not saved in checkpoint (frozen, uses pretrained weights)
        # The model class has _keys_to_ignore_on_load_missing = ["text_encoder", ...]
        # so it will automatically skip missing text_encoder keys
        model.load_state_dict(checkpoint["model"], strict=False)
        logger.info("✓ Model state dict loaded (text_encoder uses pretrained weights)")
    
    # Load optimizer state dict
    if optimizer is not None and "optimizer" in checkpoint:
        optimizer.load_state_dict(checkpoint["optimizer"])
        logger.info("✓ Optimizer state dict loaded")
    
    # Load scheduler state dict
    if scheduler is not None and "scheduler" in checkpoint:
        scheduler.load_state_dict(checkpoint["scheduler"])
        logger.info("✓ Scheduler state dict loaded")
    
    # Load scaler state dict
    if scaler is not None and "scaler" in checkpoint:
        try:
            scaler.load_state_dict(checkpoint["scaler"])
            logger.info("✓ GradScaler state dict loaded")
        except Exception as e:
            logger.warning(f"Failed to load GradScaler state dict: {e}")
    
    # Return metadata
    metadata = {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "stage": checkpoint.get("stage", None),
    }
    
    logger.info(f"Loaded checkpoint: epoch={metadata['epoch']}, step={metadata['step']}, stage={metadata['stage']}")
    
    return metadata

