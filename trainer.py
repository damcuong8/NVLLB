"""
Trainer class for SeamlessM4T v2 curriculum learning
Extracted from train_kaggle.py for better modularity
"""

import logging
import time
import traceback
from typing import Optional, Dict
from contextlib import nullcontext
from tqdm import tqdm
import gc

import torch
import torch.distributed as dist

from configs import TrainingConfig
from training_stages import get_kd_alpha
from checkpoint_utils import save_checkpoint
from memory_tracker import MemoryTracker, log_memory_stats, print_memory_summary
from evaluation import Evaluator
from utils import compute_token_kd_loss
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP


logger = logging.getLogger(__name__)

# Enable memory profiling
torch.cuda.memory._record_memory_history(enabled=True)

# Check wandb availability
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


def log_detailed_memory_stats(rank: int = 0, step: int = 0, phase: str = ""):
    """Log detailed memory statistics"""
    if rank != 0:
        return
    
    logger.info(f"\n{'='*70}")
    logger.info(f"DETAILED MEMORY STATS [{phase}] - Step {step}")
    logger.info(f"{'='*70}")
    
    # GPU Memory
    allocated = torch.cuda.memory_allocated() / 1024**3
    reserved = torch.cuda.memory_reserved() / 1024**3
    max_allocated = torch.cuda.max_memory_allocated() / 1024**3
    max_reserved = torch.cuda.max_memory_reserved() / 1024**3
    
    logger.info(f"GPU Memory Allocated:     {allocated:.2f} GB")
    logger.info(f"GPU Memory Reserved:      {reserved:.2f} GB")
    logger.info(f"GPU Memory Max Allocated: {max_allocated:.2f} GB")
    logger.info(f"GPU Memory Max Reserved:  {max_reserved:.2f} GB")
    logger.info(f"GPU Memory Cached:        {(reserved - allocated):.2f} GB")
    
    # Memory summary
    logger.info(f"\nMemory Summary:")
    logger.info(torch.cuda.memory_summary(abbreviated=True))
    logger.info(f"{'='*70}\n")


def save_memory_snapshot(filename: str = "memory_snapshot.pickle"):
    """Save memory snapshot for debugging"""
    try:
        torch.cuda.memory._dump_snapshot(filename)
        logger.info(f"Memory snapshot saved to {filename}")
    except Exception as e:
        logger.warning(f"Failed to save memory snapshot: {e}")


def clear_cuda_cache(rank: int = 0):
    """Clear CUDA cache and run garbage collection"""
    if rank == 0:
        logger.info("Clearing CUDA cache and running garbage collection...")
    
    gc.collect()
    torch.cuda.empty_cache()
    
    if rank == 0:
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        logger.info(f"After cleanup - Allocated: {allocated:.2f} GB, Reserved: {reserved:.2f} GB")


class CurriculumTrainer:
    """
    Trainer for curriculum learning with SeamlessM4T v2.
    
    Args:
        model: The model to train (possibly FSDP-wrapped)
        train_dataloader: DataLoader for training data
        optimizer: Optimizer
        scheduler: Learning rate scheduler
        config: Training configuration
        rank: Process rank
    """
    
    def __init__(
        self,
        model,
        train_dataloader,
        optimizer,
        scheduler,
        config: TrainingConfig,
        rank: int,
        teacher_model=None,
        processor=None,
        feature_extractor=None,
    ):
        self.model = model
        self.teacher_model = teacher_model if teacher_model is not None else None
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.rank = rank
        self.processor = processor
        self.feature_extractor = feature_extractor
        
        # Setup AMP
        self.use_amp = getattr(config, "use_amp", True) and torch.cuda.is_available()
        self.scaler = ShardedGradScaler('cuda', initial_scale=2**15) if self.use_amp and self.config.use_fsdp  else None
        
        # Track scaler scale for overflow detection
        self._last_scaler_scale = None
        self._overflow_detected_last_step = False  # Flag to trigger detailed checks
        
        # Training state
        self.global_step = 0  # Number of optimizer updates (effective training steps)
        self.dataloader_iter = iter(train_dataloader)
        
        # Memory tracking
        self.memory_tracker = MemoryTracker(
            rank=rank,
            log_to_wandb=getattr(config, "use_wandb", False),
        )
        
        # Setup evaluator
        self.evaluator = None
        if processor is not None and feature_extractor is not None:
            self.evaluator = Evaluator(
                model=model,
                processor=processor,
                feature_extractor=feature_extractor,
                config=config,
                rank=rank,
            )
            logger.info("Evaluator initialized")
        
        # Initialize last scaler scale
        if self.use_amp and self.scaler is not None:
            try:
                initial_scale = getattr(self.scaler, '_scale', None)
                if initial_scale is not None:
                    self._last_scaler_scale = initial_scale.item() if hasattr(initial_scale, 'item') else float(initial_scale)
            except Exception:
                pass
        
        logger.info(f"Trainer initialized (AMP={self.use_amp}, rank={rank})")
    
    def _get_next_batch(self):
        """Get next batch from dataloader, cycling if needed"""
        try:
            batch = next(self.dataloader_iter)
        except StopIteration:
            self.dataloader_iter = iter(self.train_dataloader)
            batch = next(self.dataloader_iter)
        
        # Move batch to device
        batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        return batch
    
    def _log_batch_masks(self, batch, stage: str, step_in_stage: int):
        """Log attention masks and token IDs for debugging"""
        if self.rank != 0:
            return
        
        debug_examples = max(1, int(getattr(self.config, "debug_mask_max_examples", 1)))
        debug_tokens = max(1, int(getattr(self.config, "debug_mask_max_tokens", 32)))
        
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
        
        # Log raw token IDs for comparison (pivot text + target labels)
        token_tensors = {
            "text_input_pivot_ids": batch.get("text_input_pivot_ids"),
            "labels_input_ids": batch.get("labels_input_ids"),
            "labels": batch.get("labels"),  # includes -100 positions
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

    def _log_sample_predictions(self, batch, audio_logits, step_in_stage: int):
        """Log reference vs predicted tokens and top vocab stats for one sample"""
        try:
            tokenizer = getattr(self.processor, "tokenizer", None)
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
            if sample_idx >= labels_cpu.size(0):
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

                logger.info(f"[Step {step_in_stage}] Token position {pos} (token {token_pos_idx + 1}/3) - Top {top_k} vocab:")
                for rank_idx in range(top_k):
                    vocab_id = top_indices[rank_idx].item()
                    prob = top_probs[rank_idx].item()
                    vocab_text = tokenizer.decode([vocab_id], skip_special_tokens=False)
                    logger.info(f"  Rank {rank_idx + 1}: vocab_id={vocab_id}, prob={prob:.6f}, text='{vocab_text}'")

        except Exception as debug_error:
            logger.warning(f"Failed to log reference/predicted tokens: {debug_error}")
    
    def _training_step(self, batch, stage: str, step_in_stage: int, total_steps_in_stage: int):
        """
        Perform one training step.
        
        Returns:
            Dictionary with loss components
        """
        try:
            # Get dynamic KD alpha
            kd_alpha = get_kd_alpha(self.config, stage, step_in_stage, total_steps_in_stage)
            
            # Log audio durations in this batch
            if "audio_durations" in batch and self.rank == 0:
                durations = batch["audio_durations"]
                if durations:
                    min_dur = min(durations)
                    max_dur = max(durations)
                    avg_dur = sum(durations) / len(durations)
                    
                    # Log every 50 steps
                    if step_in_stage % 50 == 0:
                        logger.info(f"Batch audio: min={min_dur:.1f}s, max={max_dur:.1f}s, avg={avg_dur:.1f}s")
            
            # Log memory before forward pass (every 100 steps)
            if step_in_stage % 100 == 0:
                log_detailed_memory_stats(self.rank, self.global_step, f"Before Forward (Step {step_in_stage})")
            
            # Forward pass (with autocast if AMP enabled)
            with self.memory_tracker.track("forward"):
                teacher_outputs = None
                if self.config.use_kd:
                    with torch.no_grad():
                        with torch.amp.autocast('cuda', enabled=self.use_amp):
                            teacher_outputs = self.teacher_model(
                                input_ids=batch["text_input_pivot_ids"],
                                attention_mask=batch["text_pivot_attention_mask"],
                                labels=batch["labels"],
                                training=False,
                            )
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(
                        input_features=batch["audio_input_features"],
                        labels=batch["labels"],
                        attention_mask=batch["audio_attention_mask"],
                    )
                    
                    # Unpack outputs
                    ce_loss, audio_logits = outputs.loss, outputs.logits
                    
                    # Compute KD loss only if teacher outputs are available
                    if teacher_outputs is not None: 
                        text_pivot_logits = teacher_outputs.logits
                        # Bỏ qua token đầu tiên khi tính KD loss
                        labels_for_kd = batch["labels"].clone()
                        labels_for_kd[:, 0] = -100  # Mask token đầu tiên
                        kd_loss, n_valid_tokens = compute_token_kd_loss(text_pivot_logits, audio_logits, labels_for_kd)
                        # Combined loss with dynamic KD weight
                        loss = self.config.weight_ce * ce_loss + kd_alpha * kd_loss / n_valid_tokens
                    else:
                        # No KD, use only CE loss
                        loss = self.config.weight_ce * ce_loss
                        kd_loss = torch.tensor(0.0, device=ce_loss.device)
                        n_valid_tokens = 1
                    
                    # Scale loss for gradient accumulation (division before backward)
                    loss = loss / self.config.gradient_accumulation_steps
                    
                    # Check forward outputs for NaN/Inf (especially when overflow is detected)
                    if self.rank == 0:
                        # Check if overflow was detected in previous step or during logging
                        check_forward = (
                            self._overflow_detected_last_step or  # Detailed check after overflow
                            step_in_stage % self.config.logging_steps == 0  # Regular logging
                        )
                        if check_forward:
                            self._check_forward_outputs(outputs, step_in_stage)
                            # Also check individual loss components
                            if ce_loss is not None:
                                self._check_tensor_for_nan_inf(ce_loss, "CE Loss", step_in_stage)
                            if kd_loss is not None and kd_loss.item() != 0:
                                self._check_tensor_for_nan_inf(kd_loss, "KD Loss", step_in_stage)
                            self._check_tensor_for_nan_inf(loss, "Total Loss", step_in_stage)
                            if audio_logits is not None:
                                self._check_tensor_for_nan_inf(audio_logits, "Audio Logits", step_in_stage)

            if self.rank == 0 and step_in_stage % 20 == 0:
                self._log_sample_predictions(batch, audio_logits, step_in_stage)
            
            # Log memory after forward pass (every 100 steps)
            if step_in_stage % 100 == 0:
                log_detailed_memory_stats(self.rank, self.global_step, f"After Forward (Step {step_in_stage})")
            
            # Backward pass (use scaler if AMP)
            with self.memory_tracker.track("backward"):
                # Enable anomaly detection if overflow was detected in previous step
                # This will help identify exactly where NaN/Inf occurs during backward
                use_anomaly_detection = (
                    self.rank == 0 and 
                    self._overflow_detected_last_step
                )
                
                if use_anomaly_detection:
                    logger.warning(
                        f"[Step {step_in_stage}] 🔍 Enabling torch.autograd.detect_anomaly() "
                        f"to trace NaN/Inf source during backward..."
                    )
                    # Use context manager for anomaly detection
                    anomaly_context = torch.autograd.detect_anomaly()
                else:
                    # Use a no-op context manager
                    anomaly_context = nullcontext()
                
                try:
                    with anomaly_context:
                        if self.use_amp and self.scaler is not None:
                            self.scaler.scale(loss).backward()
                        else:
                            loss.backward()
                except RuntimeError as e:
                    if use_anomaly_detection:
                        # Anomaly detection will raise RuntimeError with detailed info
                        logger.error(
                            f"\n{'='*70}\n"
                            f"[Step {step_in_stage}] ⚠️  ANOMALY DETECTED DURING BACKWARD!\n"
                            f"{'='*70}\n"
                            f"Error: {e}\n"
                            f"{'='*70}\n"
                        )
                        # Log the full traceback
                        logger.error(f"Full traceback:\n{traceback.format_exc()}")
                    # Re-raise to see full traceback
                    raise
            
            # Note: We don't check gradients here after backward because:
            # 1. With AMP, gradients are still scaled (won't show NaN/Inf yet)
            # 2. Best time to check is after unscale_ in _optimizer_step
            # 3. We'll check there when flag is set or during logging
            
            # Log memory after backward pass (every 100 steps)
            if step_in_stage % 100 == 0:
                log_detailed_memory_stats(self.rank, self.global_step, f"After Backward (Step {step_in_stage})")
            
            return {
                "loss": loss.item() * self.config.gradient_accumulation_steps,
                "ce_loss": ce_loss.item() if ce_loss is not None else 0.0,
                "kd_loss": kd_loss.item() if kd_loss is not None else 0.0,
                "kd_alpha": kd_alpha,
            }
        
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"\n{'='*70}")
            logger.error(f"CUDA OUT OF MEMORY ERROR at step {self.global_step}")
            logger.error(f"{'='*70}")
            
            # Log batch audio durations that caused OOM
            if "audio_durations" in batch:
                durations = batch["audio_durations"]
                if durations:
                    logger.error(f"OOM BATCH DETAILS:")
                    logger.error(f"  Batch size: {len(durations)}")
                    logger.error(f"  Audio durations:")
                    for i, dur in enumerate(durations):
                        logger.error(f"    Sample {i}: {dur:.2f}s")
                    logger.error(f"  Min: {min(durations):.2f}s")
                    logger.error(f"  Max: {max(durations):.2f}s")
                    logger.error(f"  Avg: {sum(durations)/len(durations):.2f}s")
                    logger.error(f"  Total: {sum(durations):.2f}s")
            
            # Log detailed memory stats
            log_detailed_memory_stats(self.rank, self.global_step, "OOM Error")
            
            # Save memory snapshot for debugging
            save_memory_snapshot(f"oom_snapshot_step_{self.global_step}.pickle")
            
            # Clear cache and try to recover
            clear_cuda_cache(self.rank)
            
            raise e
    
    def _optimizer_step(self):
        """Perform optimizer step with gradient clipping"""
        with self.memory_tracker.track("optimizer_step"):
            # If AMP, unscale before gradient clipping
            if self.use_amp and self.scaler is not None:
                self.scaler.unscale_(self.optimizer)
                
                # Check gradients AFTER unscale_ - this is the best time to detect overflow
                # because gradients are unscaled (may contain NaN/Inf) but not yet cleared
                if self.rank == 0:
                    # Always check gradients after unscale when:
                    # 1. Overflow was detected in previous step (flag set) - check next step
                    # 2. During regular logging - proactive check
                    should_check = (
                        self._overflow_detected_last_step or  # Overflow was detected in previous logging
                        self.global_step % self.config.logging_steps == 0  # Regular logging
                    )
                    
                    # Also proactively check for NaN/Inf in gradients (might indicate upcoming overflow)
                    if not should_check:
                        # Quick check: scan for any NaN/Inf in gradients
                        has_issues = False
                        try:
                            for name, param in self.model.named_parameters():
                                if param.grad is not None:
                                    grad = param.grad
                                    if torch.isnan(grad).any() or torch.isinf(grad).any():
                                        has_issues = True
                                        break
                        except Exception:
                            pass
                        
                        if has_issues:
                            should_check = True
                            logger.warning(
                                f"[Step {self.global_step}] ⚠️  NaN/Inf detected in gradients! "
                                f"Performing detailed check..."
                            )
                    
                    if should_check:
                        logger.info(f"[Step {self.global_step}] Checking gradients after unscale_...")
                        self._check_gradients(self.model, self.global_step)
                        # Reset flag after check
                        if self._overflow_detected_last_step:
                            self._overflow_detected_last_step = False
            
            # Gradient clipping (if requested)
            if self.config.max_grad_norm > 0:
                FSDP.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            
            # Optimizer step (use scaler when AMP)
            if self.use_amp and self.scaler is not None:
                # Check for overflow right before step (after unscale, gradients still have overflow info)
                overflow_occurred = False
                try:
                    device = torch.cuda.current_device()
                    overflow_buf = self.scaler._get_overflow_buf(device)  # type: ignore[attr-defined]
                    if overflow_buf is not None and overflow_buf.item() > 0:
                        overflow_occurred = True
                        if self.rank == 0:
                            logger.warning(
                                f"[Step {self.global_step}] ⚠️  Overflow detected before scaler.step()! "
                                f"Value: {overflow_buf.item():.0f}"
                            )
                            # Check gradients one more time if we haven't already
                            if not self._overflow_detected_last_step:
                                self._check_gradients(self.model, self.global_step)
                except (AttributeError, TypeError):
                    pass
                
                self.scaler.step(self.optimizer)
                self.scaler.update()
                
                # Check if scale decreased (indicates overflow occurred)
                if self.rank == 0 and self._last_scaler_scale is not None:
                    try:
                        current_scale = getattr(self.scaler, '_scale', None)
                        if current_scale is not None:
                            current_scale_val = current_scale.item() if hasattr(current_scale, 'item') else float(current_scale)
                            backoff_factor = getattr(self.scaler, '_backoff_factor', 0.5)
                            expected_scale_after_overflow = self._last_scaler_scale * backoff_factor
                            
                            # If scale decreased, overflow occurred in this step
                            if abs(current_scale_val - expected_scale_after_overflow) < 1.0:
                                if not overflow_occurred:  # Only log if we didn't already detect it
                                    logger.warning(
                                        f"[Step {self.global_step}] ⚠️  Overflow detected via scale change "
                                        f"({self._last_scaler_scale:.1f} → {current_scale_val:.1f})! "
                                        f"Gradients were already cleared, but will check in next step."
                                    )
                    except Exception:
                        pass
                
                # Check overflow buffer after update (log periodically)
                if self.global_step % self.config.logging_steps == 0:
                    overflow_val = self.scaler_get_overflow_buf()
                    if overflow_val is not None:
                        logger.info(f"[Rank {self.rank}] After scaler.update() - Overflow buffer: {overflow_val:.0f}")
            else:
                self.optimizer.step()
            
            # Scheduler step
            try:
                self.scheduler.step()
            except Exception as e:
                logger.debug(f"Scheduler step failed: {e}")
            
            # Zero gradients
            self.optimizer.zero_grad(set_to_none=True)

    def _check_tensor_for_nan_inf(self, tensor, name: str, step: int) -> bool:
        """Check if tensor contains NaN or Inf values"""
        if tensor is None:
            return False
        
        try:
            if not isinstance(tensor, torch.Tensor):
                return False
            
            has_nan = torch.isnan(tensor).any().item()
            has_inf = torch.isinf(tensor).any().item()
            
            if has_nan or has_inf:
                num_nan = torch.isnan(tensor).sum().item() if has_nan else 0
                num_inf = torch.isinf(tensor).sum().item() if has_inf else 0
                total_elements = tensor.numel()
                nan_pct = (num_nan / total_elements * 100) if total_elements > 0 else 0
                inf_pct = (num_inf / total_elements * 100) if total_elements > 0 else 0
                
                logger.warning(
                    f"[Step {step}] ⚠️  {name} contains NaN/Inf: "
                    f"NaN: {num_nan}/{total_elements} ({nan_pct:.2f}%), "
                    f"Inf: {num_inf}/{total_elements} ({inf_pct:.2f}%), "
                    f"shape: {tuple(tensor.shape)}, dtype: {tensor.dtype}"
                )
                
                # Log min/max/mean if tensor is finite
                finite_mask = torch.isfinite(tensor)
                if finite_mask.any():
                    finite_vals = tensor[finite_mask]
                    logger.warning(
                        f"[Step {step}]   {name} finite stats: "
                        f"min={finite_vals.min().item():.6f}, "
                        f"max={finite_vals.max().item():.6f}, "
                        f"mean={finite_vals.mean().item():.6f}"
                    )
                
                return True
        except Exception as e:
            logger.debug(f"Failed to check {name} for NaN/Inf: {e}")
        
        return False
    
    def _check_forward_outputs(self, outputs, step: int):
        """Check forward pass outputs for NaN/Inf"""
        if outputs is None:
            return
        
        issues_found = False
        
        # Check loss
        if hasattr(outputs, 'loss') and outputs.loss is not None:
            if self._check_tensor_for_nan_inf(outputs.loss, "Loss", step):
                issues_found = True
        
        # Check logits
        if hasattr(outputs, 'logits') and outputs.logits is not None:
            if self._check_tensor_for_nan_inf(outputs.logits, "Logits", step):
                issues_found = True
                # Check logits statistics
                logits = outputs.logits
                if torch.isfinite(logits).any():
                    finite_logits = logits[torch.isfinite(logits)]
                    logger.info(
                        f"[Step {step}] Logits stats: "
                        f"min={finite_logits.min().item():.2f}, "
                        f"max={finite_logits.max().item():.2f}, "
                        f"mean={finite_logits.mean().item():.2f}, "
                        f"std={finite_logits.std().item():.2f}"
                    )
        
        # Check other outputs
        for key, value in outputs.__dict__.items():
            if key not in ['loss', 'logits'] and isinstance(value, torch.Tensor):
                if self._check_tensor_for_nan_inf(value, f"Output.{key}", step):
                    issues_found = True
        
        return issues_found
    
    def _check_gradients(self, model, step: int, max_layers_to_log: int = 10):
        """Check gradients for NaN/Inf and identify problematic layers"""
        if model is None:
            return
        
        problematic_layers = []
        total_params = 0
        params_with_nan = 0
        params_with_inf = 0
        
        try:
            for name, param in model.named_parameters():
                if param.grad is not None:
                    total_params += 1
                    grad = param.grad
                    
                    has_nan = torch.isnan(grad).any().item()
                    has_inf = torch.isinf(grad).any().item()
                    
                    if has_nan or has_inf:
                        num_nan = torch.isnan(grad).sum().item() if has_nan else 0
                        num_inf = torch.isinf(grad).sum().item() if has_inf else 0
                        total_elements = grad.numel()
                        
                        problematic_layers.append({
                            'name': name,
                            'shape': tuple(grad.shape),
                            'num_nan': num_nan,
                            'num_inf': num_inf,
                            'total': total_elements,
                            'nan_pct': (num_nan / total_elements * 100) if total_elements > 0 else 0,
                            'inf_pct': (num_inf / total_elements * 100) if total_elements > 0 else 0,
                        })
                        
                        params_with_nan += 1 if has_nan else 0
                        params_with_inf += 1 if has_inf else 0
                    else:
                        # Check for very large gradients
                        grad_norm = grad.abs().max().item()
                        if grad_norm > 1e6:
                            problematic_layers.append({
                                'name': name,
                                'shape': tuple(grad.shape),
                                'issue': 'very_large_grad',
                                'grad_norm': grad_norm,
                            })
        
        except Exception as e:
            logger.warning(f"[Step {step}] Failed to check gradients: {e}")
            return
        
        if problematic_layers:
            logger.warning(
                f"\n{'='*70}\n"
                f"[Step {step}] ⚠️  GRADIENT OVERFLOW DETECTED!\n"
                f"{'='*70}"
            )
            logger.warning(
                f"Total parameters checked: {total_params}\n"
                f"Parameters with NaN: {params_with_nan}\n"
                f"Parameters with Inf: {params_with_inf}"
            )
            
            # Log top problematic layers
            num_to_log = min(len(problematic_layers), max_layers_to_log)
            logger.warning(f"\nTop {num_to_log} problematic layers:")
            for i, layer_info in enumerate(problematic_layers[:num_to_log]):
                if 'issue' in layer_info and layer_info['issue'] == 'very_large_grad':
                    logger.warning(
                        f"  {i+1}. {layer_info['name']}: "
                        f"Very large gradient (max={layer_info['grad_norm']:.2e}), "
                        f"shape={layer_info['shape']}"
                    )
                else:
                    logger.warning(
                        f"  {i+1}. {layer_info['name']}: "
                        f"NaN: {layer_info['num_nan']}/{layer_info['total']} ({layer_info['nan_pct']:.2f}%), "
                        f"Inf: {layer_info['num_inf']}/{layer_info['total']} ({layer_info['inf_pct']:.2f}%), "
                        f"shape={layer_info['shape']}"
                    )
            
            if len(problematic_layers) > max_layers_to_log:
                logger.warning(f"  ... and {len(problematic_layers) - max_layers_to_log} more layers")
            
            logger.warning(f"{'='*70}\n")
        else:
            # Log gradient statistics if no issues
            if step % self.config.logging_steps == 0:
                try:
                    total_norm = 0.0
                    param_count = 0
                    for param in model.parameters():
                        if param.grad is not None:
                            param_norm = param.grad.data.norm(2)
                            total_norm += param_norm.item() ** 2
                            param_count += 1
                    total_norm = total_norm ** (1. / 2)
                    logger.debug(f"[Step {step}] Gradient norm: {total_norm:.6f} ({param_count} params)")
                except Exception:
                    pass

    def scaler_get_overflow_buf(self) -> Optional[float]:
        """Helper to inspect GradScaler overflow buffer for debugging"""
        if not self.use_amp:
            return None
        
        if self.scaler is None:
            return None
        
        # Try method 1: _get_overflow_buf (PyTorch internal API)
        try:
            device = torch.cuda.current_device()
            overflow_buf = self.scaler._get_overflow_buf(device)  # type: ignore[attr-defined]
            if overflow_buf is not None:
                overflow_val = float(overflow_buf.item())
                return overflow_val
        except (AttributeError, TypeError):
            pass
        except Exception as e:
            logger.debug(f"[Rank {self.rank}] _get_overflow_buf failed: {e}")
        
        # Try method 2: Check _found_inf attribute (if available)
        try:
            if hasattr(self.scaler, '_found_inf'):
                found_inf = self.scaler._found_inf  # type: ignore[attr-defined]
                if isinstance(found_inf, torch.Tensor):
                    return float(found_inf.item())
                elif isinstance(found_inf, (int, float)):
                    return float(found_inf)
        except Exception as e:
            logger.debug(f"[Rank {self.rank}] _found_inf check failed: {e}")
        
        # Try method 3: Check per-optimizer states
        try:
            if hasattr(self.scaler, '_per_optimizer_states'):
                states = self.scaler._per_optimizer_states  # type: ignore[attr-defined]
                if id(self.optimizer) in states:
                    opt_state = states[id(self.optimizer)]
                    if 'found_inf' in opt_state:
                        found_inf = opt_state['found_inf']
                        if isinstance(found_inf, torch.Tensor):
                            return float(found_inf.item())
                        elif isinstance(found_inf, (int, float)):
                            return float(found_inf)
        except Exception as e:
            logger.debug(f"[Rank {self.rank}] _per_optimizer_states check failed: {e}")
        
        return None
    
    def _log_metrics(self, metrics: dict, stage: str, step_in_stage: int):
        """Log training metrics"""
        if self.rank != 0:
            return
        
        current_lr = self.scheduler.get_last_lr()[0] if hasattr(self.scheduler, "get_last_lr") else None
        
        log_msg = (
            f"Stage {stage} | Step {step_in_stage} (Global: {self.global_step}) | "
            f"Loss: {metrics['loss']:.4f} | CE: {metrics['ce_loss']:.4f} | "
            f"KD: {metrics['kd_loss']:.4f} (α={metrics['kd_alpha']:.3f})"
        )
        if current_lr is not None:
            log_msg += f" | LR: {current_lr:.2e}"
        
        logger.info(log_msg)
        
        # Log current memory
        current_mem = self.memory_tracker.get_current_memory()
        logger.info(
            f"  Memory: {current_mem['allocated_gb']:.2f}GB allocated, "
            f"{current_mem['max_allocated_gb']:.2f}GB peak"
        )

        # Log GradScaler overflow buffer and detect overflow via scale changes
        overflow_val = self.scaler_get_overflow_buf()
        overflow_detected = False
        
        if overflow_val is not None:
            logger.info(f"  GradScaler overflow buffer: {overflow_val:.0f}")
            if overflow_val > 0:
                overflow_detected = True
                self._overflow_detected_last_step = True  # Trigger detailed checks next step
                logger.warning(f"  ⚠️  Overflow detected! Value: {overflow_val:.0f}")
                logger.warning(
                    f"  🔍 Will perform detailed NaN/Inf checks in next step to identify source..."
                )
        else:
            # Try to detect overflow by scale changes
            if self.use_amp and self.scaler is not None:
                try:
                    current_scale = getattr(self.scaler, '_scale', None)
                    if current_scale is not None:
                        current_scale_val = current_scale.item() if hasattr(current_scale, 'item') else float(current_scale)
                        
                        # Check if scale decreased (indicates overflow)
                        if self._last_scaler_scale is not None:
                            backoff_factor = getattr(self.scaler, '_backoff_factor', 0.5)
                            expected_scale_after_overflow = self._last_scaler_scale * backoff_factor
                            
                            # If scale decreased by backoff_factor, overflow occurred
                            if abs(current_scale_val - expected_scale_after_overflow) < 1.0:
                                overflow_detected = True
                                self._overflow_detected_last_step = True  # Trigger detailed checks next step
                                logger.warning(
                                    f"  ⚠️  Overflow detected via scale change! "
                                    f"Scale: {self._last_scaler_scale:.1f} → {current_scale_val:.1f} "
                                    f"(backoff: {backoff_factor})"
                                )
                                logger.warning(
                                    f"  🔍 Will perform detailed NaN/Inf checks in next step to identify source..."
                                )
                            elif current_scale_val < self._last_scaler_scale:
                                # Scale decreased but not by expected amount
                                overflow_detected = True
                                self._overflow_detected_last_step = True
                                logger.warning(
                                    f"  ⚠️  Scale decreased unexpectedly! "
                                    f"Scale: {self._last_scaler_scale:.1f} → {current_scale_val:.1f}"
                                )
                        
                        # Update last scale
                        self._last_scaler_scale = current_scale_val
                        
                        # Log scaler state
                        growth_factor = getattr(self.scaler, '_growth_factor', None)
                        backoff_factor = getattr(self.scaler, '_backoff_factor', None)
                        overflow_status = "⚠️ OVERFLOW" if overflow_detected else "OK"
                        logger.info(
                            f"  GradScaler: {overflow_status} | "
                            f"Scale: {current_scale_val:.1f}, "
                            f"Growth: {growth_factor}, Backoff: {backoff_factor}"
                        )
                    else:
                        logger.info(f"  GradScaler overflow buffer: N/A (scale unavailable)")
                except Exception as e:
                    logger.info(f"  GradScaler overflow buffer: N/A (error: {e})")
            elif not self.use_amp:
                logger.info(f"  GradScaler overflow buffer: N/A (AMP disabled)")
            elif self.scaler is None:
                logger.info(f"  GradScaler overflow buffer: N/A (scaler is None)")
            else:
                logger.info(f"  GradScaler overflow buffer: N/A (method unavailable)")
        
        # Log to wandb
        if self.config.use_wandb and WANDB_AVAILABLE:
            log_dict = {
                "train/loss": metrics['loss'],
                "train/ce_loss": metrics['ce_loss'],
                "train/kd_loss": metrics['kd_loss'],
                "train/kd_alpha": metrics['kd_alpha'],
                "train/stage": stage,
                "train/step_in_stage": step_in_stage,
                "train/global_step": self.global_step,
            }
            if current_lr is not None:
                log_dict["train/learning_rate"] = current_lr
            if overflow_val is not None:
                log_dict["train/scaler_overflow_buf"] = overflow_val
            
            # Add scaler metrics
            log_dict["train/scaler_overflow_detected"] = 1.0 if overflow_detected else 0.0
            if self.use_amp and self.scaler is not None:
                try:
                    current_scale = getattr(self.scaler, '_scale', None)
                    if current_scale is not None:
                        scale_val = current_scale.item() if hasattr(current_scale, 'item') else float(current_scale)
                        log_dict["train/scaler_scale"] = scale_val
                except Exception:
                    pass
            
            # Add memory metrics
            log_dict.update({
                f"memory/current_allocated_gb": current_mem['allocated_gb'],
                f"memory/current_peak_gb": current_mem['max_allocated_gb'],
            })
            
            wandb.log(log_dict, step=self.global_step)
    
    def _should_save_checkpoint(self, step_in_stage: int) -> bool:
        """Check if checkpoint should be saved"""
        return step_in_stage % self.config.save_steps == 0
    
    def _log_model_info_before_checkpoint(self, stage: str, step_in_stage: int):
        """Log trainable parameters and key model state dict keys before saving checkpoint"""
        if self.rank != 0:
            return
        
        try:
            # Count trainable parameters
            total_params = sum(p.numel() for p in self.model.parameters())
            trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            non_trainable_params = total_params - trainable_params
            
            logger.info(f"\n{'='*70}")
            logger.info(f"📊 MODEL INFO BEFORE CHECKPOINT (Stage {stage}, Step {step_in_stage})")
            logger.info(f"{'='*70}")
            logger.info(f"Total parameters:      {total_params:,} ({total_params/1e6:.2f}M)")
            logger.info(f"Trainable parameters:   {trainable_params:,} ({trainable_params/1e6:.2f}M)")
            logger.info(f"Non-trainable params:   {non_trainable_params:,} ({non_trainable_params/1e6:.2f}M)")
            logger.info(f"Trainable ratio:       {100*trainable_params/total_params:.2f}%")
            
            # Get state dict keys (handle FSDP wrapped models)
            # Note: For FSDP models, we use named_parameters to avoid expensive state_dict gathering
            # This is more efficient and gives us the same information about keys
            try:
                from torch.distributed.fsdp import FSDP
                
                if isinstance(self.model, FSDP):
                    # For FSDP models, use named_parameters which is more efficient
                    # This gives us parameter names without gathering full state dict
                    named_params = dict(self.model.named_parameters())
                    # Also get buffers
                    named_buffers = dict(self.model.named_buffers())
                    # Combine to get all keys
                    state_dict = {**named_params, **named_buffers}
                else:
                    # For non-FSDP models, we can safely get state_dict
                    state_dict = self.model.state_dict()
            except (ImportError, AttributeError):
                # Fallback: use named_parameters for all models
                named_params = dict(self.model.named_parameters())
                named_buffers = dict(self.model.named_buffers())
                state_dict = {**named_params, **named_buffers}
            
            # Group keys by component
            key_groups = {}
            for key in sorted(state_dict.keys()):
                if "." in key:
                    component = key.split(".")[0]
                else:
                    component = "root"
                if component not in key_groups:
                    key_groups[component] = []
                key_groups[component].append(key)
            
            # Log key components and their counts
            logger.info(f"\n🔑 Model State Dict Keys ({len(state_dict)} total keys):")
            for component in sorted(key_groups.keys()):
                keys = key_groups[component]
                logger.info(f"  [{component}]: {len(keys)} keys")
                
                # Show first few key examples for each component
                if len(keys) > 0:
                    num_examples = min(5, len(keys))
                    for i, key in enumerate(keys[:num_examples]):
                        tensor = state_dict[key]
                        if isinstance(tensor, torch.Tensor):
                            shape_str = str(tuple(tensor.shape))
                            dtype_str = str(tensor.dtype)
                            logger.info(f"    - {key}: shape={shape_str}, dtype={dtype_str}")
                        else:
                            logger.info(f"    - {key}: {type(tensor).__name__}")
                    if len(keys) > num_examples:
                        logger.info(f"    ... and {len(keys) - num_examples} more keys")
            
            # Log important component keys (speech_encoder, text_decoder, lm_head)
            important_components = ["speech_encoder", "text_decoder", "lm_head", "text_encoder"]
            logger.info(f"\n🎯 Important Component Keys:")
            for comp in important_components:
                if comp in key_groups:
                    comp_keys = key_groups[comp]
                    # Count parameters in this component
                    comp_params = 0
                    for key in comp_keys:
                        tensor = state_dict[key]
                        if isinstance(tensor, torch.Tensor):
                            comp_params += tensor.numel()
                    logger.info(f"  [{comp}]: {len(comp_keys)} keys, {comp_params:,} params ({comp_params/1e6:.2f}M)")
            
            logger.info(f"{'='*70}\n")
            
        except Exception as e:
            logger.warning(f"Failed to log model info before checkpoint: {e}")
    
    def _should_run_evaluation(self) -> bool:
        """Check if evaluation should be run based on global step"""
        return (
            self.config.eval_steps > 0 and 
            self.global_step % self.config.eval_steps == 0 and
            self.global_step > 0
        )
    
    def run_evaluation(
        self,
        eval_dataset_path: str = "Test_S2T_Bahnar/oneway_test.csv",
        beam_size: int = 5,
        max_samples: Optional[int] = None,
        stage: str = "",
    ) -> Dict:
        """
        Run evaluation on test set.
        
        Args:
            eval_dataset_path: Path to evaluation CSV
            beam_size: Beam size for beam search
            max_samples: Max samples to evaluate (None for all)
            stage: Current stage name
            
        Returns:
            Dictionary with BLEU scores
        """
        if self.evaluator is None:
            logger.warning("Evaluator not initialized, skipping evaluation")
            return {}
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Running evaluation on {eval_dataset_path}")
        logger.info(f"{'='*70}")
        
        bleu_scores = self.evaluator.evaluate(
            eval_dataset_path=eval_dataset_path,
            audio_col=getattr(self.config, 'eval_audio_col', 'source'),
            vi_col="Tiếng Việt",
            en_col="Tiếng Anh",
            batch_size=self.config.eval_batch_size,
            beam_size=beam_size,
            max_samples=max_samples,
            stage=stage,
            global_step=self.global_step,
        )
        
        return bleu_scores
    
    def train_stage(
        self,
        stage: str,
        num_steps: int,
    ) -> int:
        """
        Train for one stage of curriculum learning.
        
        Args:
            stage: Stage name (e.g., "A", "B", "C")
            num_steps: Number of steps to train
            
        Returns:
            Updated global step count
        """
        self.model.train()
        
        # Accumulators for logging
        total_loss = 0.0
        total_ce_loss = 0.0
        total_kd_loss = 0.0
        
        logger.info(f"Starting Stage {stage} training for {num_steps} steps")
        
        # Clear cache before starting stage
        clear_cuda_cache(self.rank)
        
        # Log memory at start of stage
        log_detailed_memory_stats(self.rank, self.global_step, f"Start of Stage {stage}")
        
        # Start memory tracking for this stage
        self.memory_tracker.start_tracking()
        
        # Timing accumulators
        last_log_time = time.time()
        stage_start_time = last_log_time
        # num_steps is the number of optimizer updates, so we need to iterate
        # num_steps * gradient_accumulation_steps times to get num_steps updates
        total_iterations = num_steps * self.config.gradient_accumulation_steps
        pbar = tqdm(total=total_iterations, desc=f"Stage {stage}", disable=self.rank != 0, dynamic_ncols=True)
        for iteration in range(1, total_iterations + 1):
            batch = self._get_next_batch()
            
            # Calculate step_in_stage based on optimizer updates (aligned with global_step)
            # step_in_stage should represent the number of optimizer updates in this stage
            step_in_stage = (iteration - 1) // self.config.gradient_accumulation_steps + 1
            
            # Training step
            loss_dict = self._training_step(batch, stage, step_in_stage, num_steps)
            
            # Accumulate losses
            total_loss += loss_dict['loss']
            total_ce_loss += loss_dict['ce_loss']
            total_kd_loss += loss_dict['kd_loss']
            
            # Update weights on accumulation boundary
            if iteration % self.config.gradient_accumulation_steps == 0:
                self._optimizer_step()
                # Increment global step (number of optimizer updates)
                self.global_step += 1
            
            # Update progress bar every iteration
            if self.rank == 0:
                pbar.update(1)
            
            # Periodic logging (only log when we complete an optimizer step at logging boundary)
            if (step_in_stage % self.config.logging_steps == 0 and 
                iteration % self.config.gradient_accumulation_steps == 0):
                # Calculate timing metrics
                current_time = time.time()
                elapsed = current_time - last_log_time
                # steps_per_sec is optimizer steps per second
                steps_per_sec = self.config.logging_steps / elapsed if elapsed > 0 else 0.0
                
                # Estimate time remaining
                remaining_steps = num_steps - step_in_stage
                eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
                eta_str = f"{int(eta_seconds // 60)}m{int(eta_seconds % 60)}s"
                
                # Calculate number of iterations since last log
                # step_in_stage represents optimizer steps, so we need to account for gradient accumulation
                num_iterations_since_log = self.config.logging_steps * self.config.gradient_accumulation_steps
                
                avg_metrics = {
                    'loss': total_loss / num_iterations_since_log,
                    'ce_loss': total_ce_loss / num_iterations_since_log,
                    'kd_loss': total_kd_loss / num_iterations_since_log,
                    'kd_alpha': loss_dict['kd_alpha'],
                    'steps_per_sec': steps_per_sec,
                    'eta_str': eta_str,
                }
                self._log_metrics(avg_metrics, stage, step_in_stage)
                if self.rank == 0:
                    pbar.set_postfix({
                        'loss': f"{avg_metrics['loss']:.4f}",
                        'it/s': f"{steps_per_sec:.2f}",
                        'ETA': eta_str
                    })
                
                # Update last log time
                last_log_time = current_time
                
                # Log memory summary periodically (every 10 logging steps)
                if (step_in_stage // self.config.logging_steps) % 100 == 0:
                    self.memory_tracker.log_summary(step=self.global_step)
                
                # Reset accumulators
                total_loss = 0.0
                total_ce_loss = 0.0
                total_kd_loss = 0.0
            
            # Save checkpoint (only save when we complete an optimizer step at checkpoint boundary)
            if (self._should_save_checkpoint(step_in_stage) and 
                iteration % self.config.gradient_accumulation_steps == 0):
                # Log model info before saving checkpoint
                self._log_model_info_before_checkpoint(stage, step_in_stage)
                
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=0,
                    step=step_in_stage,
                    config=self.config,
                    rank=self.rank,
                    scaler=self.scaler.state_dict() if self.scaler is not None else None,
                    stage=stage
                )
            
            # Run periodic evaluation (only on rank 0)
            if self._should_run_evaluation() and self.rank == 0:
                logger.info(f"\n{'='*70}")
                logger.info(f"Periodic evaluation at global step {self.global_step}")
                logger.info(f"{'='*70}")
                
                self.run_evaluation(
                    eval_dataset_path=self.config.eval_dataset_path,
                    beam_size=self.config.eval_beam_size,
                    max_samples=self.config.eval_max_samples_periodic,
                    stage=f"{stage}_step{self.global_step}",
                )
        
        if self.rank == 0:
            pbar.close()
        
        logger.info(f"✓ Completed Stage {stage} ({num_steps} steps)")
        
        # Clear cache after stage
        clear_cuda_cache(self.rank)
        
        # Log memory at end of stage
        log_detailed_memory_stats(self.rank, self.global_step, f"End of Stage {stage}")
        
        # Log final memory summary for this stage
        self.memory_tracker.log_summary(step=self.global_step)
        print_memory_summary(rank=self.rank)
        
        return self.global_step

