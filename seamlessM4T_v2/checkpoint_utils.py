"""
Checkpoint management utilities for SeamlessM4T v2 training
"""

import copy
import io
import json
import logging
import os
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist
import torch.distributed.checkpoint as dcp
from torch.distributed.checkpoint.state_dict import (
    StateDictOptions,
    get_state_dict,
    set_state_dict,
)
from torch.distributed.checkpoint.stateful import Stateful
from torchdata.stateful_dataloader import StatefulDataLoader

from configs import TrainingConfig


logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Environment / optional dependency setup
# ---------------------------------------------------------------------------


def _load_env_file(env_file: str = "key.env") -> bool:
    """Load environment variables from a .env file if it exists."""
    env_path = Path(env_file)
    if not env_path.exists():
        return False
    try:
        with open(env_path) as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                if "=" in line:
                    key, value = line.split("=", 1)
                    key = key.strip()
                    value = value.strip().strip('"').strip("'")
                    if key not in os.environ:
                        os.environ[key] = value
        return True
    except Exception:
        return False


_load_env_file("key.env") or _load_env_file(".env")

try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False

try:
    from huggingface_hub import HfApi
    HF_HUB_AVAILABLE = True
except ImportError:
    HF_HUB_AVAILABLE = False
    logger.warning("huggingface_hub not available; HF Hub checkpoint upload is disabled")


# ---------------------------------------------------------------------------
# Private helpers
# ---------------------------------------------------------------------------


def _capture_dataloader_state(dataloader: Optional[StatefulDataLoader]) -> Optional[Mapping]:
    """Best-effort serialisation of a stateful dataloader's state."""
    if dataloader is None or not hasattr(dataloader, "state_dict"):
        return None
    try:
        state = dataloader.state_dict()
        return state if isinstance(state, Mapping) else state
    except Exception as exc:
        logger.warning(f"Failed to capture dataloader state_dict: {exc}")
        return None


def _log_rank_value_discrepancy(name: str, value, rank: int) -> None:
    """Gather a value across ranks and log discrepancies for debugging."""
    if not dist.is_available() or not dist.is_initialized():
        return
    try:
        world_size = dist.get_world_size()
    except Exception:
        return
    gathered = [None] * world_size
    try:
        dist.all_gather_object(gathered, value)
    except Exception as exc:
        if rank == 0:
            logger.debug(f"[Checkpoint Debug] Failed to gather {name}: {exc}")
        return
    unique_values: dict = {}
    for idx, val in enumerate(gathered):
        unique_values.setdefault(val, []).append(idx)
    if rank == 0:
        if len(unique_values) > 1:
            logger.error(f"[Checkpoint Debug] {name} mismatch across ranks: {unique_values}")
        else:
            logger.debug(f"[Checkpoint Debug] {name} consistent across ranks: {value}")


def _resolve_checkpoint_dir(path: str) -> str:
    """
    Resolve a user-provided path to the directory that contains DCP shards.

    Accepts:
    - A file inside a ``checkpoint-*`` directory.
    - A ``checkpoint-*`` directory itself.
    - A parent directory containing ``checkpoint-*`` sub-directories
      (the latest one by step number is returned).
    """
    if not path:
        raise FileNotFoundError("Empty checkpoint path provided")

    if os.path.isfile(path):
        candidate = os.path.dirname(path)
        if os.path.basename(candidate).startswith("checkpoint-"):
            return candidate
        raise FileNotFoundError(f"Checkpoint directory not found for file path: {path}")

    if os.path.isdir(path):
        if os.path.basename(path).startswith("checkpoint-"):
            return path
        subdirs = []
        for entry in os.listdir(path):
            full = os.path.join(path, entry)
            if os.path.isdir(full) and entry.startswith("checkpoint-"):
                try:
                    step_val = int(entry.split("-")[-1])
                except Exception:
                    step_val = -1
                subdirs.append((step_val, full))
        if not subdirs:
            raise FileNotFoundError(f"No checkpoint-* directories found under {path}")
        return max(subdirs, key=lambda x: x[0])[1]

    raise FileNotFoundError(f"Checkpoint path does not exist: {path}")


def _has_dcp_artifacts(checkpoint_dir: str) -> bool:
    """Return True if *checkpoint_dir* contains DCP shard files."""
    if os.path.isfile(os.path.join(checkpoint_dir, ".metadata")):
        return True
    try:
        return any(
            e.startswith("__") and e.endswith(".distcp")
            for e in os.listdir(checkpoint_dir)
        )
    except Exception:
        return False


def _maybe_init_process_group_for_checkpoint() -> bool:
    """Initialise a single-rank process group for DCP if none exists.

    Returns True when a new group was created (caller should destroy it later).
    """
    if not dist.is_available() or dist.is_initialized():
        return False
    backend = "nccl" if torch.cuda.is_available() else "gloo"
    dist.init_process_group(backend=backend, rank=0, world_size=1)
    return True


def _try_parse_step(name: str) -> Optional[int]:
    """Parse the step number from a *checkpoint-<step>* directory name."""
    try:
        return int(name.split("-")[-1])
    except Exception:
        return None


def _build_state_dict_options() -> StateDictOptions:
    """Return the standard StateDictOptions used for saving/loading."""
    return StateDictOptions(
        full_state_dict=True,
        cpu_offload=True,
        ignore_frozen_params=False,
        keep_submodule_prefixes=True,
        strict=True,
        broadcast_from_rank0=True,
        flatten_optimizer_state_dict=False,
    )


def _dist_barrier() -> None:
    """Call dist.barrier() when distributed training is active."""
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def _finalize_distributed_save(
    model,
    optimizer,
    *,
    is_rank0: bool,
    state_ref=None,
    checkpoint_dir: Optional[str] = None,
    uploaded: bool = False,
) -> None:
    """Post-save cleanup: free caches, sync ranks, optionally remove local dir."""
    del state_ref
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass
    _dist_barrier()

    if uploaded and checkpoint_dir and is_rank0:
        try:
            shutil.rmtree(checkpoint_dir)
            logger.info(f"Deleted local checkpoint dir: {checkpoint_dir}")
        except Exception:
            logger.warning(f"Could not delete local checkpoint dir: {checkpoint_dir}")

    try:
        model.train()
    except Exception:
        pass
    try:
        optimizer.zero_grad(set_to_none=True)
    except Exception:
        pass
    _dist_barrier()


def _gather_full_checkpoint(
    model,
    optimizer,
    scheduler,
    scaler,
    *,
    save_optimizer_state: bool,
    meta: dict,
) -> tuple:
    """
    Gather the full (non-sharded) model and optimizer state on rank-0.

    Returns:
        ``(checkpoint_dict, dcp_state)`` where *dcp_state* is the raw result of
        ``get_state_dict`` and *checkpoint_dict* is a serialisation-ready dict.
    """
    gather_options = _build_state_dict_options()
    dcp_state = get_state_dict(
        model,
        [optimizer] if (optimizer is not None and save_optimizer_state) else [],
        options=gather_options,
    )
    if not isinstance(dcp_state, dict) or "model" not in dcp_state:
        raise RuntimeError(
            "get_state_dict returned unexpected result while materialising checkpoint"
        )
    checkpoint_dict: dict = {"model": dcp_state.get("model")}
    if save_optimizer_state:
        optim_state = dcp_state.get("optimizer") or dcp_state.get("optim")
        if optim_state is not None:
            checkpoint_dict["optimizer"] = optim_state
        if scheduler is not None:
            try:
                checkpoint_dict["scheduler"] = scheduler.state_dict()
            except Exception:
                logger.warning("Could not collect scheduler.state_dict()")
        if scaler is not None:
            try:
                checkpoint_dict["scaler"] = scaler.state_dict()
            except Exception as exc:
                logger.warning(f"Could not collect GradScaler state: {exc}")
    checkpoint_dict.update(meta)
    return checkpoint_dict, dcp_state


def _upload_checkpoint_to_hf_hub(
    checkpoint: dict,
    step: int,
    stage: Optional[str],
    config: TrainingConfig,
) -> bool:
    """Upload an in-memory checkpoint dict to Hugging Face Hub.

    Returns True on success, False on failure.
    """
    if not HF_HUB_AVAILABLE:
        return False
    hf_repo = getattr(config, "hf_repo_id", None)
    if not hf_repo:
        logger.warning("hf_repo_id not set in config; skipping HF Hub upload")
        return False
    try:
        api = HfApi()
        buf = io.BytesIO()
        torch.save(checkpoint, buf)
        buf.seek(0)
        tag = f"step-{step}" + (f"-{stage}" if stage else "")
        path_in_repo = f"checkpoints/checkpoint-{step}/pytorch_model.bin"
        api.upload_file(
            path_or_fileobj=buf,
            path_in_repo=path_in_repo,
            repo_id=hf_repo,
            repo_type="model",
            commit_message=f"Upload checkpoint {tag}",
        )
        logger.info(f"✓ Uploaded checkpoint {tag} to {hf_repo}/{path_in_repo}")
        return True
    except Exception as exc:
        logger.error(f"HF Hub upload failed: {exc}")
        return False


def _upload_checkpoint_to_wandb(
    archive_path: str,
    step: int,
    stage: Optional[str],
    config: TrainingConfig,
) -> None:
    """Upload a checkpoint archive to Weights & Biases as an artifact."""
    if not WANDB_AVAILABLE:
        return
    try:
        tag = f"step-{step}" + (f"-{stage}" if stage else "")
        artifact = wandb.Artifact(
            name=f"checkpoint-{tag}",
            type="model",
            metadata={"step": step, "stage": stage},
        )
        artifact.add_file(archive_path)
        wandb.log_artifact(artifact)
        logger.info(f"✓ Uploaded checkpoint {tag} to wandb")
    except Exception as exc:
        logger.error(f"wandb checkpoint upload failed: {exc}")


# ---------------------------------------------------------------------------
# AppState – Stateful wrapper for DCP
# ---------------------------------------------------------------------------


class AppState(Stateful):
    def __init__(
        self,
        model,
        optimizer=None,
        scheduler=None,
        scaler=None,
        state_dict_options: Optional[StateDictOptions] = None,
        meta: Optional[dict] = None,
        dataloader_state: Optional[dict] = None,
    ):
        self.model = model
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.scaler = scaler
        self.state_dict_options = state_dict_options
        self.meta = meta or {}
        self.dataloader_state = dataloader_state

    def state_dict(self) -> dict:
        model_state, optim_state = get_state_dict(
            self.model,
            [self.optimizer] if self.optimizer is not None else [],
            options=self.state_dict_options,
        )
        out: dict = {"model": model_state}
        if optim_state is not None:
            out["optim"] = optim_state
        out["meta"] = dict(self.meta)
        try:
            if self.scheduler is not None:
                out["scheduler"] = self.scheduler.state_dict()
        except Exception:
            pass
        try:
            if self.scaler is not None:
                out["scaler"] = self.scaler.state_dict()
        except Exception:
            pass
        if self.dataloader_state is not None:
            out["dataloader"] = self.dataloader_state
        return out

    def load_state_dict(self, state_dict: dict) -> None:
        set_state_dict(
            self.model,
            self.optimizer,
            model_state_dict=state_dict.get("model"),
            optim_state_dict=state_dict.get("optim"),
            options=self.state_dict_options,
        )
        if "scheduler" in state_dict and self.scheduler is not None:
            try:
                self.scheduler.load_state_dict(state_dict["scheduler"])
            except Exception:
                logger.warning("Failed to load scheduler state dict")
        if "scaler" in state_dict and self.scaler is not None:
            try:
                self.scaler.load_state_dict(state_dict["scaler"])
            except Exception:
                logger.warning("Failed to load scaler state dict")
        if "meta" in state_dict:
            self.meta.update(state_dict["meta"])
        if "dataloader" in state_dict:
            self.dataloader_state = state_dict["dataloader"]


# ---------------------------------------------------------------------------
# Save helpers
# ---------------------------------------------------------------------------


def _save_single_gpu_checkpoint(
    model,
    optimizer,
    scheduler,
    *,
    epoch: int,
    step: int,
    global_step: Optional[int],
    stage: Optional[str],
    scaler,
    config: TrainingConfig,
    dataloader: Optional[StatefulDataLoader] = None,
) -> None:
    """Write a single-file PyTorch checkpoint (non-distributed path)."""
    checkpoint_step = global_step if global_step is not None else step
    base_dir = getattr(config, "checkpoint_dir", None) or os.path.join(
        config.output_dir, "checkpoints"
    )
    if getattr(config, "save_total_limit", None) is not None:
        # Free one slot before writing the next checkpoint to reduce disk pressure.
        _cleanup_old_checkpoints(config, base_dir, keep_latest_n=max(config.save_total_limit - 1, 1))
    checkpoint_dir = os.path.join(base_dir, f"checkpoint-{checkpoint_step}")
    os.makedirs(checkpoint_dir, exist_ok=True)
    checkpoint_file = os.path.join(checkpoint_dir, "pytorch_model.bin")

    save_optimizer_state = getattr(config, "save_optimizer_state", True)

    model_state = model.state_dict()
    if any(k.startswith("_orig_mod.") for k in model_state):
        logger.info("Stripping _orig_mod. prefix from state dict (torch.compile artifact)")
        model_state = {k.replace("_orig_mod.", ""): v for k, v in model_state.items()}

    scaler_state = None
    if scaler is not None and save_optimizer_state:
        scaler_state = scaler.state_dict() if hasattr(scaler, "state_dict") else scaler

    checkpoint = {
        "model": model_state,
        "optimizer": optimizer.state_dict() if save_optimizer_state else None,
        "scheduler": scheduler.state_dict() if save_optimizer_state else None,
        "scaler": scaler_state,
        "epoch": epoch,
        "step": step,
        "global_step": global_step if global_step is not None else step,
        "dataloader": _capture_dataloader_state(dataloader),
    }
    if stage is not None:
        checkpoint["stage"] = stage

    logger.info(f"Saving checkpoint to {checkpoint_file} (single GPU)")
    torch.save(checkpoint, checkpoint_file)
    logger.info(f"✓ Checkpoint saved to {checkpoint_file}")

    if getattr(config, "save_total_limit", None) is not None:
        _cleanup_old_checkpoints(config, base_dir)


def _save_distributed_checkpoint_with_retry(
    state_to_save: dict,
    checkpoint_dir: str,
    *,
    is_rank0: bool,
    max_retries: int = 3,
    retry_delay: float = 2.0,
) -> None:
    """Call dcp.save with exponential-backoff retry on transient IO errors.

    All ranks must participate since dcp.save is a collective operation.
    """
    for attempt in range(max_retries):
        try:
            if is_rank0 and attempt > 0:
                logger.info(f"Checkpoint save attempt {attempt + 1}/{max_retries}…")
            dcp.save(state_to_save, checkpoint_id=checkpoint_dir)
            if is_rank0:
                logger.info(f"✓ Checkpoint saved to {checkpoint_dir}")
            return
        except RuntimeError as exc:
            msg = str(exc)
            is_io_error = "unexpected pos" in msg or "inline_container" in msg
            if is_io_error and attempt < max_retries - 1:
                _dist_barrier()
                if is_rank0:
                    logger.warning(f"Save attempt {attempt + 1} failed: {msg}. Retrying…")
                    shutil.rmtree(checkpoint_dir, ignore_errors=True)
                time.sleep(retry_delay * (attempt + 1))
                _dist_barrier()
                continue
            if is_rank0:
                logger.error(f"Checkpoint save failed: {msg}")
            raise
        except Exception as exc:
            if is_rank0:
                logger.error(f"Unexpected checkpoint save error: {exc}")
            raise
    raise RuntimeError("Failed to save checkpoint after all retry attempts")


def _extract_metric_value(metrics: Optional[dict], metric_name: str) -> Optional[float]:
    """Extract metric value from possibly nested metrics dict."""
    if not metrics:
        return None
    aliases = {
        "chrf++": "chrf_plus",
        "chrff++": "chrf_plus",
        "chrf_plus": "chrf_plus",
        "bleu": "bleu",
    }
    lookup_name = aliases.get(metric_name.lower(), metric_name)
    value = metrics.get(lookup_name)
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, Mapping):
        for nested_val in value.values():
            if isinstance(nested_val, (int, float)):
                return float(nested_val)
    return None


def _update_best_checkpoints(
    *,
    config: TrainingConfig,
    base_dir: str,
    checkpoint_dir: str,
    checkpoint_step: int,
    stage: Optional[str],
    eval_metrics: Optional[dict],
    is_rank0: bool,
) -> None:
    """Track and save one global best checkpoint using weighted raw metric score."""
    if not is_rank0 or not getattr(config, "save_best_checkpoints", False) or not eval_metrics:
        return

    metrics_to_track = getattr(config, "best_checkpoint_metrics", None) or ["bleu", "chrf_plus"]
    state_file = os.path.join(base_dir, "best_checkpoints.json")
    try:
        with open(state_file, "r", encoding="utf-8") as f:
            best_state = json.load(f)
    except Exception:
        best_state = {}
    current_metrics: dict[str, float] = {}

    for metric_name in metrics_to_track:
        score = _extract_metric_value(eval_metrics, metric_name)
        if score is None:
            continue
        current_metrics[metric_name] = score

    if not current_metrics:
        return

    weights_cfg = getattr(config, "best_checkpoint_weights", None) or {}
    sum_weights = 0.0
    weighted_score = 0.0
    weighted_breakdown: dict[str, dict] = {}

    for metric_name, raw_score in current_metrics.items():
        weight = float(weights_cfg.get(metric_name, 1.0))
        if weight <= 0:
            continue
        weighted_score += raw_score * weight
        sum_weights += weight
        weighted_breakdown[metric_name] = {
            "raw": raw_score,
            "weight": weight,
            "contribution": raw_score * weight,
        }

    if sum_weights <= 0:
        return
    current_composite_score = weighted_score / sum_weights

    best_single = best_state.get("best_single", {})
    prev_composite_score = float(best_single.get("composite_score", float("-inf")))
    is_new_best = current_composite_score > prev_composite_score

    if is_new_best:
        best_dir = os.path.join(base_dir, "best")
        try:
            if os.path.exists(best_dir):
                shutil.rmtree(best_dir, ignore_errors=True)
            shutil.copytree(checkpoint_dir, best_dir)
            best_state["best_single"] = {
                "composite_score": current_composite_score,
                "metrics": current_metrics,
                "weighted_metrics": weighted_breakdown,
                "step": checkpoint_step,
                "stage": stage,
                "path": best_dir,
            }
            logger.info(
                "New global best checkpoint: composite=%.6f (prev=%.6f), step=%s, metrics=%s",
                current_composite_score,
                prev_composite_score,
                checkpoint_step,
                current_metrics,
            )
        except Exception as exc:
            logger.warning(f"Failed to update global best checkpoint: {exc}")

    best_state["last_eval"] = {
        "step": checkpoint_step,
        "stage": stage,
        "metrics": current_metrics,
        "composite_score": current_composite_score,
        "weighted_metrics": weighted_breakdown,
    }
    try:
        with open(state_file, "w", encoding="utf-8") as f:
            json.dump(best_state, f, ensure_ascii=False, indent=2)
    except Exception as exc:
        logger.warning(f"Failed to persist best checkpoint state: {exc}")


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def save_checkpoint(
    model,
    optimizer,
    scheduler,
    epoch: int,
    step: int,
    config: TrainingConfig,
    rank: int,
    scaler=None,
    stage: Optional[str] = None,
    dataloader=None,
    global_step: Optional[int] = None,
    eval_metrics: Optional[dict] = None,
) -> None:
    """
    Save a training checkpoint.

    Automatically selects the appropriate format:

    - **Single GPU**: standard ``pytorch_model.bin`` via ``torch.save``.
    - **Distributed**: DCP sharded format via ``torch.distributed.checkpoint``.

    Optionally uploads to Hugging Face Hub or Weights & Biases per *config*.
    """
    is_distributed = dist.is_available() and dist.is_initialized()
    if not is_distributed:
        _save_single_gpu_checkpoint(
            model, optimizer, scheduler,
            epoch=epoch, step=step, global_step=global_step,
            stage=stage, scaler=scaler, config=config, dataloader=dataloader,
        )
        checkpoint_step = global_step if global_step is not None else step
        base_dir = getattr(config, "checkpoint_dir", None) or os.path.join(
            config.output_dir, "checkpoints"
        )
        checkpoint_dir = os.path.join(base_dir, f"checkpoint-{checkpoint_step}")
        _update_best_checkpoints(
            config=config,
            base_dir=base_dir,
            checkpoint_dir=checkpoint_dir,
            checkpoint_step=checkpoint_step,
            stage=stage,
            eval_metrics=eval_metrics,
            is_rank0=True,
        )
        return

    is_rank0 = rank == 0
    checkpoint_step = global_step if global_step is not None else step
    base_dir = getattr(config, "checkpoint_dir", None) or os.path.join(
        config.output_dir, "checkpoints"
    )
    checkpoint_dir = os.path.join(base_dir, f"checkpoint-{checkpoint_step}")
    save_optimizer_state = getattr(config, "save_optimizer_state", True)
    if getattr(config, "save_total_limit", None) is not None:
        # Free one slot before writing the next checkpoint to reduce disk pressure.
        _cleanup_old_checkpoints(config, base_dir, keep_latest_n=max(config.save_total_limit - 1, 1))

    # Disk space check
    stat = shutil.disk_usage(base_dir if os.path.exists(base_dir) else config.output_dir)
    free_gb = stat.free / (1024 ** 3)
    if free_gb < 2.0 and is_rank0:
        logger.warning(f"⚠️ Low disk space: {free_gb:.2f} GB free — attempting cloud-only save")

    meta = {"epoch": epoch, "step": step}
    if global_step is not None:
        meta["global_step"] = global_step
    if stage is not None:
        meta["stage"] = stage

    app_state = AppState(
        model=model,
        optimizer=optimizer if save_optimizer_state else None,
        scheduler=scheduler if save_optimizer_state else None,
        scaler=scaler if save_optimizer_state else None,
        state_dict_options=_build_state_dict_options(),
        meta=meta,
        dataloader_state=_capture_dataloader_state(dataloader),
    )
    state_to_save = {"app": app_state}

    os.makedirs(base_dir, exist_ok=True)
    if os.path.exists(checkpoint_dir) and is_rank0:
        logger.warning(f"Removing stale checkpoint dir: {checkpoint_dir}")
        shutil.rmtree(checkpoint_dir, ignore_errors=True)
    _dist_barrier()

    stat = shutil.disk_usage(base_dir if os.path.exists(base_dir) else config.output_dir)
    free_gb = stat.free / (1024 ** 3)
    if free_gb < 1.0:
        raise RuntimeError(f"Insufficient disk space: {free_gb:.2f} GB free (need ≥1 GB)")
    if is_rank0:
        logger.info(f"Disk space: {free_gb:.2f} GB free")

    _save_distributed_checkpoint_with_retry(
        state_to_save, checkpoint_dir, is_rank0=is_rank0
    )

    _update_best_checkpoints(
        config=config,
        base_dir=base_dir,
        checkpoint_dir=checkpoint_dir,
        checkpoint_step=checkpoint_step,
        stage=stage,
        eval_metrics=eval_metrics,
        is_rank0=is_rank0,
    )

    if not is_rank0:
        _finalize_distributed_save(model, optimizer, is_rank0=False)
        return

    # --- Rank-0 post-save actions ---
    uploaded_to_hf = False
    if getattr(config, "use_hf_hub", False) and HF_HUB_AVAILABLE:
        checkpoint_dict, dcp_state = _gather_full_checkpoint(
            model, optimizer, scheduler, scaler,
            save_optimizer_state=save_optimizer_state, meta=meta,
        )
        uploaded_to_hf = _upload_checkpoint_to_hf_hub(checkpoint_dict, step, stage, config)
        if uploaded_to_hf:
            logger.info(f"✓ Step {step} checkpoint uploaded to HF Hub")
            if getattr(config, "save_total_limit", None) is not None:
                _cleanup_old_checkpoints(config, base_dir, keep_latest_n=0)
            _finalize_distributed_save(
                model, optimizer, is_rank0=True,
                state_ref=dcp_state.get("model"), uploaded=True,
            )
            return

    wandb_uploaded = False
    if (
        getattr(config, "use_wandb", False)
        and getattr(config, "wandb_save_checkpoints", False)
        and WANDB_AVAILABLE
    ):
        archive_base = os.path.join(base_dir, f"checkpoint-{step}")
        archive_path = shutil.make_archive(archive_base, "gztar", root_dir=checkpoint_dir)
        _upload_checkpoint_to_wandb(archive_path, step, stage, config)
        wandb_uploaded = True
        try:
            os.remove(archive_path)
            shutil.rmtree(checkpoint_dir)
        except Exception:
            pass
        logger.info("✓ Checkpoint uploaded to wandb; local copy cleaned up")

    if not uploaded_to_hf and not wandb_uploaded and getattr(config, "save_total_limit", None) is not None:
        _cleanup_old_checkpoints(config, base_dir)

    _finalize_distributed_save(
        model, optimizer, is_rank0=True,
        checkpoint_dir=checkpoint_dir, uploaded=wandb_uploaded,
    )


def resume_training_state(
    checkpoint_path: str,
    model,
    optimizer=None,
    scheduler=None,
    config: TrainingConfig = None,
    dataloader: Optional[StatefulDataLoader] = None,
    scaler=None,
) -> dict:
    """
    Restore training state from a DCP checkpoint.

    Args:
        checkpoint_path: Path to a ``checkpoint-*`` dir or its parent.
        model: Model instance to load weights into.
        optimizer: Optional optimizer instance.
        scheduler: Optional LR scheduler.
        config: Training configuration (required).
        dataloader: Optional StatefulDataLoader to restore.
        scaler: Optional GradScaler instance.

    Returns:
        Metadata dict (``epoch``, ``step``, ``global_step``, ``stage``, …).
    """
    if config is None:
        raise ValueError("TrainingConfig must be provided when resuming from checkpoint")

    checkpoint_dir = _resolve_checkpoint_dir(checkpoint_path)
    save_optim = getattr(config, "save_optimizer_state", True)

    app_state = AppState(
        model=model,
        optimizer=optimizer if (optimizer is not None and save_optim) else None,
        scheduler=scheduler if (scheduler is not None and save_optim) else None,
        scaler=scaler if (scaler is not None and save_optim) else None,
        state_dict_options=_build_state_dict_options(),
    )

    logger.info(f"Loading training state from: {checkpoint_dir}")
    dcp.load({"app": app_state}, checkpoint_id=checkpoint_dir)
    _sanitize_optimizer_param_groups(optimizer)

    if dataloader is not None and app_state.dataloader_state is not None:
        if hasattr(dataloader, "load_state_dict"):
            try:
                dataloader.load_state_dict(app_state.dataloader_state)
                logger.info("✓ Restored dataloader state")
            except Exception as exc:
                logger.warning(f"Failed to load dataloader state_dict: {exc}")
        else:
            logger.warning("Dataloader does not implement load_state_dict; skipping")

    meta = dict(app_state.meta)
    meta.setdefault("stage", None)
    meta.setdefault("step", 0)
    meta.setdefault("global_step", 0)

    _dist_barrier()
    logger.info(
        f"✓ Training state loaded – stage={meta.get('stage')}, "
        f"step={meta.get('step')}, global_step={meta.get('global_step')}"
    )
    return meta


def _cleanup_old_checkpoints(
    config: TrainingConfig,
    checkpoint_dir: Optional[str] = None,
    keep_latest_n: Optional[int] = None,
) -> None:
    """
    Delete old local checkpoints that exceed *save_total_limit*.

    Cloud checkpoints (wandb / HF Hub) are not affected.
    """
    if checkpoint_dir is None:
        checkpoint_dir = getattr(config, "checkpoint_dir", None) or os.path.join(
            config.output_dir, "checkpoints"
        )
    if not os.path.exists(checkpoint_dir):
        return

    checkpoints = []
    try:
        for name in os.listdir(checkpoint_dir):
            if not name.startswith("checkpoint-"):
                continue
            step_num = _try_parse_step(name)
            if step_num is not None:
                checkpoints.append((step_num, name))
    except Exception as exc:
        logger.warning(f"Failed to list checkpoints in {checkpoint_dir}: {exc}")
        return

    checkpoints.sort(key=lambda x: x[0])
    limit = keep_latest_n if keep_latest_n is not None else config.save_total_limit
    if len(checkpoints) <= limit:
        return

    to_remove = checkpoints[:-limit] if limit > 0 else checkpoints
    for _, name in to_remove:
        old_path = os.path.join(checkpoint_dir, name)
        try:
            logger.info(f"Removing old checkpoint: {old_path}")
            shutil.rmtree(old_path)
        except Exception as exc:
            logger.warning(f"Failed to remove {old_path}: {exc}")


def _normalise_checkpoint_format(checkpoint: dict) -> dict:
    """Convert DCP-wrapped checkpoints (``{"app": {...}}``) to flat format."""
    if "app" not in checkpoint or not isinstance(checkpoint["app"], dict):
        return checkpoint
    app = checkpoint["app"]
    logger.info("Detected DCP-wrapped checkpoint; converting to flat format…")
    meta = app.get("meta", {})
    new: dict = {}
    if "model" in app:
        new["model"] = app["model"]
    new["optimizer"] = app.get("optim") or app.get("optimizer")
    if "scheduler" in app:
        new["scheduler"] = app["scheduler"]
    if "scaler" in app:
        new["scaler"] = app["scaler"]
    new["epoch"] = meta.get("epoch", 0)
    new["step"] = meta.get("step", 0)
    new["global_step"] = meta.get("global_step", meta.get("step", 0))
    new["stage"] = meta.get("stage", None)
    logger.info(
        f"Converted: epoch={new['epoch']}, step={new['step']}, "
        f"global_step={new['global_step']}, stage={new['stage']}"
    )
    return new


def _sanitize_optimizer_param_groups(optimizer) -> None:
    """Remove non-tensor entries from optimizer.param_groups[*]['params'] with warnings."""
    if optimizer is None or not hasattr(optimizer, "param_groups"):
        return

    dirty_group_count = 0
    removed_total = 0
    for group_idx, group in enumerate(optimizer.param_groups):
        raw_params = group.get("params", [])
        cleaned_params = []
        removed_items = []

        for param_idx, param in enumerate(raw_params):
            if isinstance(param, torch.Tensor):
                cleaned_params.append(param)
            else:
                removed_items.append((param_idx, type(param).__name__))

        if not removed_items:
            continue

        group["params"] = cleaned_params
        dirty_group_count += 1
        removed_total += len(removed_items)

        group_name = group.get("name", f"group_{group_idx}")
        group_kind = group.get("kind", "unknown")
        removed_preview = ", ".join(
            f"idx={idx}:type={type_name}" for idx, type_name in removed_items[:5]
        )
        if len(removed_items) > 5:
            removed_preview += f", ...(+{len(removed_items) - 5} more)"

        logger.warning(
            "Sanitized optimizer param group idx=%d name=%s kind=%s: removed %d invalid params [%s].",
            group_idx,
            group_name,
            group_kind,
            len(removed_items),
            removed_preview,
        )
        if not cleaned_params:
            logger.warning(
                "Optimizer param group idx=%d name=%s became empty after sanitization.",
                group_idx,
                group_name,
            )

    if dirty_group_count > 0:
        logger.warning(
            "Optimizer param group sanitization finished: %d dirty groups, %d invalid entries removed.",
            dirty_group_count,
            removed_total,
        )


def _load_model_state(model, checkpoint: dict, *, strict: bool) -> None:
    """Load model weights from *checkpoint* into *model*."""
    if "model" not in checkpoint:
        keys = list(checkpoint.keys())[:10]
        logger.warning(f"Checkpoint missing 'model' key. Top-level keys: {keys}")
        raise ValueError("Unrecognised checkpoint format: missing 'model' key")

    model_keys = set(model.state_dict().keys())
    checkpoint_model_state = checkpoint["model"]
    model_has_orig_mod = any(k.startswith("_orig_mod.") for k in model_keys)
    checkpoint_has_orig_mod = any(k.startswith("_orig_mod.") for k in checkpoint_model_state.keys())

    # Handle torch.compile key namespace mismatch.
    if model_has_orig_mod and not checkpoint_has_orig_mod:
        checkpoint_model_state = {f"_orig_mod.{k}": v for k, v in checkpoint_model_state.items()}
        logger.info("Adjusted checkpoint keys by adding '_orig_mod.' prefix")
    elif checkpoint_has_orig_mod and not model_has_orig_mod:
        checkpoint_model_state = {
            (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
            for k, v in checkpoint_model_state.items()
        }
        logger.info("Adjusted checkpoint keys by stripping '_orig_mod.' prefix")

    checkpoint_keys = set(checkpoint_model_state.keys())
    matched_keys = model_keys & checkpoint_keys
    if model_keys:
        match_ratio = (len(matched_keys) / len(model_keys)) * 100.0
        logger.info(
            "Checkpoint/model key overlap: %d/%d (%.2f%%)",
            len(matched_keys),
            len(model_keys),
            match_ratio,
        )

    try:
        missing_keys, unexpected_keys = model.load_state_dict(checkpoint_model_state, strict=strict)
    except RuntimeError as exc:
        if ("Missing key(s)" in str(exc) or "Unexpected key(s)" in str(exc)) and strict:
            logger.error(f"State dict mismatch: {exc}")
            logger.info("Retrying with strict=False…")
            missing_keys, unexpected_keys = model.load_state_dict(checkpoint_model_state, strict=False)
            logger.warning("Loaded with strict=False")
        else:
            raise

    if missing_keys:
        ignored = getattr(model, "_keys_to_ignore_on_load_missing", [])
        actual_missing = [k for k in missing_keys if not any(k.startswith(p) for p in ignored)]
        if actual_missing:
            logger.warning(f"⚠️  {len(actual_missing)} uninitialised keys:")
            for k in actual_missing[:10]:
                logger.warning(f"      - {k}")
            if len(actual_missing) > 10:
                logger.warning(f"      … and {len(actual_missing) - 10} more")
        ignored_count = len(missing_keys) - len(actual_missing)
        if ignored_count:
            logger.info(f"ℹ️  {ignored_count} keys skipped (_keys_to_ignore_on_load_missing)")

    if unexpected_keys:
        logger.warning(f"⚠️  {len(unexpected_keys)} unexpected keys in checkpoint:")
        for k in unexpected_keys[:10]:
            logger.warning(f"      - {k}")
        if len(unexpected_keys) > 10:
            logger.warning(f"      … and {len(unexpected_keys) - 10} more")

    logger.info("✓ Model state dict loaded")


def _load_optimizer_state(optimizer, scheduler, scaler, checkpoint: dict) -> None:
    """Restore optimizer, scheduler and scaler states from *checkpoint*."""
    if optimizer is not None and "optimizer" in checkpoint:
        try:
            optimizer.load_state_dict(checkpoint["optimizer"])
            logger.info("✓ Optimizer state dict loaded")
            _sanitize_optimizer_param_groups(optimizer)
        except ValueError as exc:
            # Common when optimizer param groups changed between runs.
            logger.warning(
                "Skipping optimizer state restore due to incompatible parameter groups: %s",
                exc,
            )
        except Exception as exc:
            logger.warning("Skipping optimizer state restore due to error: %s", exc)

    if scheduler is not None and "scheduler" in checkpoint:
        try:
            scheduler.load_state_dict(checkpoint["scheduler"])
            logger.info("✓ Scheduler state dict loaded")
        except Exception as exc:
            logger.warning("Skipping scheduler state restore due to error: %s", exc)

    if scaler is not None and "scaler" in checkpoint:
        try:
            scaler.load_state_dict(checkpoint["scaler"])
            logger.info("✓ GradScaler state dict loaded")
        except Exception as exc:
            logger.warning(f"Failed to load GradScaler state dict: {exc}")


def load_checkpoint(
    checkpoint_path: str,
    model,
    optimizer=None,
    scheduler=None,
    scaler=None,
    strict: bool = True,
    dataloader: Optional[StatefulDataLoader] = None,
    config: Optional[TrainingConfig] = None,
    use_dcp: Optional[bool] = None,
) -> dict:
    """
    Load a checkpoint from disk.

    Supports both the standard ``pytorch_model.bin`` format and DCP shards.
    Format is auto-detected unless *use_dcp* is specified explicitly.

    Returns:
        Metadata dict (``epoch``, ``step``, ``stage``, …).
    """
    abs_path = os.path.abspath(checkpoint_path)
    checkpoint_file = (
        abs_path if os.path.isfile(abs_path)
        else os.path.join(abs_path, "pytorch_model.bin")
    )
    file_exists = os.path.isfile(checkpoint_file)

    dcp_dir: Optional[str] = None
    try:
        dcp_dir = _resolve_checkpoint_dir(abs_path)
    except FileNotFoundError:
        pass
    has_dcp = dcp_dir is not None and _has_dcp_artifacts(dcp_dir)

    if use_dcp is None:
        use_dcp = has_dcp and not file_exists

    if use_dcp:
        if not has_dcp:
            raise FileNotFoundError(f"DCP checkpoint not found at: {checkpoint_path}")
        cfg = config or TrainingConfig()
        if optimizer is None and getattr(cfg, "save_optimizer_state", True):
            cfg = copy.deepcopy(cfg)
            cfg.save_optimizer_state = False
        initialized_pg = False
        try:
            initialized_pg = _maybe_init_process_group_for_checkpoint()
            return resume_training_state(
                checkpoint_path=dcp_dir,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=cfg,
                dataloader=dataloader,
                scaler=scaler,
            )
        finally:
            if initialized_pg and dist.is_initialized():
                try:
                    dist.destroy_process_group()
                except Exception:
                    pass

    if not file_exists:
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    logger.info(f"Loading checkpoint from {checkpoint_file}")
    checkpoint = torch.load(checkpoint_file, map_location="cpu")
    checkpoint = _normalise_checkpoint_format(checkpoint)

    _load_model_state(model, checkpoint, strict=strict)
    _load_optimizer_state(optimizer, scheduler, scaler, checkpoint)
    if dataloader is not None and "dataloader" in checkpoint and checkpoint["dataloader"] is not None:
        if hasattr(dataloader, "load_state_dict"):
            try:
                dataloader.load_state_dict(checkpoint["dataloader"])
                logger.info("✓ Restored dataloader state")
            except Exception as exc:
                logger.warning(f"Failed to load dataloader state_dict: {exc}")
        else:
            logger.warning("Dataloader does not implement load_state_dict; skipping")

    metadata = {
        "epoch": checkpoint.get("epoch", 0),
        "step": checkpoint.get("step", 0),
        "global_step": checkpoint.get("global_step", checkpoint.get("step", 0)),
        "stage": checkpoint.get("stage", None),
    }
    logger.info(
        f"Loaded checkpoint: epoch={metadata['epoch']}, "
        f"step={metadata['step']}, global_step={metadata['global_step']}, stage={metadata['stage']}"
    )
    return metadata
