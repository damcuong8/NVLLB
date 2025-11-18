"""
Trainer class for SeamlessM4T v2 curriculum learning
Extracted from train_kaggle.py for better modularity
"""

import logging
import time
from typing import Optional, Dict
from tqdm import tqdm
import gc

import torch
import torch.distributed as dist

from configs import TrainingConfig
from training_stages import get_kd_alpha
from checkpoint_utils import save_checkpoint
from memory_tracker import MemoryTracker, log_memory_stats, print_memory_summary
from evaluation import Evaluator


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
        processor=None,
        feature_extractor=None,
    ):
        self.model = model
        self.train_dataloader = train_dataloader
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.config = config
        self.rank = rank
        self.processor = processor
        self.feature_extractor = feature_extractor
        
        # Setup AMP
        self.use_amp = getattr(config, "use_amp", True) and torch.cuda.is_available()
        self.scaler = torch.amp.GradScaler('cuda') if self.use_amp else None
        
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
                with torch.amp.autocast('cuda', enabled=self.use_amp):
                    outputs = self.model(
                        audio_input_features=batch["audio_input_features"],
                        text_input_pivot_ids=batch["text_input_pivot_ids"],
                        labels=batch["labels"],
                        audio_attention_mask=batch["audio_attention_mask"],
                        text_pivot_attention_mask=batch["text_pivot_attention_mask"],
                    )
                    
                    # Unpack outputs
                    ce_loss, kd_loss, n_valid_tokens, text_logits, text_pivot_logits = outputs
                    
                    # Combined loss with dynamic KD weight
                    loss = self.config.weight_ce * ce_loss + kd_alpha * kd_loss
                    
                    # Scale loss for gradient accumulation (division before backward)
                    loss = loss / self.config.gradient_accumulation_steps
            
            # Log memory after forward pass (every 100 steps)
            if step_in_stage % 100 == 0:
                log_detailed_memory_stats(self.rank, self.global_step, f"After Forward (Step {step_in_stage})")
            
            # Backward pass (use scaler if AMP)
            with self.memory_tracker.track("backward"):
                if self.use_amp and self.scaler is not None:
                    self.scaler.scale(loss).backward()
                else:
                    loss.backward()
            
            # Log memory after backward pass (every 100 steps)
            if step_in_stage % 100 == 0:
                log_detailed_memory_stats(self.rank, self.global_step, f"After Backward (Step {step_in_stage})")
            
            return {
                "loss": loss.item() * self.config.gradient_accumulation_steps,  # Restore original scale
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
            
            # Gradient clipping (if requested)
            if self.config.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            
            # Optimizer step (use scaler when AMP)
            if self.use_amp and self.scaler is not None:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            # Scheduler step
            try:
                self.scheduler.step()
            except Exception as e:
                logger.debug(f"Scheduler step failed: {e}")
            
            # Zero gradients
            self.optimizer.zero_grad(set_to_none=True)
    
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
            
            # Add memory metrics
            log_dict.update({
                f"memory/current_allocated_gb": current_mem['allocated_gb'],
                f"memory/current_peak_gb": current_mem['max_allocated_gb'],
            })
            
            wandb.log(log_dict, step=self.global_step)
    
    def _should_save_checkpoint(self, step_in_stage: int) -> bool:
        """Check if checkpoint should be saved"""
        return step_in_stage % self.config.save_steps == 0
    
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
        pbar = tqdm(total=num_steps, desc=f"Stage {stage}", disable=self.rank != 0, dynamic_ncols=True)
        for step_in_stage in range(1, num_steps + 1):
            batch = self._get_next_batch()
            
            # Training step
            loss_dict = self._training_step(batch, stage, step_in_stage, num_steps)
            
            # Accumulate losses
            total_loss += loss_dict['loss']
            total_ce_loss += loss_dict['ce_loss']
            total_kd_loss += loss_dict['kd_loss']
            
            # Update weights on accumulation boundary
            if step_in_stage % self.config.gradient_accumulation_steps == 0:
                self._optimizer_step()
                # Increment global step (number of optimizer updates)
                self.global_step += 1
            
            # Update progress bar every iteration
            if self.rank == 0:
                pbar.update(1)
            
            # Periodic logging
            if step_in_stage % self.config.logging_steps == 0:
                # Calculate timing metrics
                current_time = time.time()
                elapsed = current_time - last_log_time
                steps_per_sec = self.config.logging_steps / elapsed if elapsed > 0 else 0.0
                
                # Estimate time remaining
                remaining_steps = num_steps - step_in_stage
                eta_seconds = remaining_steps / steps_per_sec if steps_per_sec > 0 else 0
                eta_str = f"{int(eta_seconds // 60)}m{int(eta_seconds % 60)}s"
                
                avg_metrics = {
                    'loss': total_loss / self.config.logging_steps,
                    'ce_loss': total_ce_loss / self.config.logging_steps,
                    'kd_loss': total_kd_loss / self.config.logging_steps,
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
                if (step_in_stage // self.config.logging_steps) % 10 == 0:
                    self.memory_tracker.log_summary(step=self.global_step)
                
                # Reset accumulators
                total_loss = 0.0
                total_ce_loss = 0.0
                total_kd_loss = 0.0
            
            # Save checkpoint
            if self._should_save_checkpoint(step_in_stage):
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=0,
                    step=self.global_step,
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


def train_stage(
    model,
    train_dataloader,
    optimizer,
    scheduler,
    config: TrainingConfig,
    rank: int,
    stage: str,
    num_steps: int,
    global_step_offset: int = 0,
) -> int:
    """
    Standalone function for training a single stage (backward compatibility).
    
    Args:
        model: The model
        train_dataloader: Training dataloader
        optimizer: Optimizer
        scheduler: LR scheduler
        config: Training configuration
        rank: Process rank
        stage: Stage name
        num_steps: Number of steps
        global_step_offset: Starting global step
        
    Returns:
        Updated global step count
    """
    trainer = CurriculumTrainer(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        rank=rank,
    )
    trainer.global_step = global_step_offset
    
    trainer.train_stage(stage, num_steps)
    
    return trainer.global_step

