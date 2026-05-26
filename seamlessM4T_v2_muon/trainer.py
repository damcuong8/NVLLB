"""
Trainer class for SeamlessM4T v2 curriculum learning
Extracted from train_kaggle.py for better modularity
"""

import logging
import time
from typing import Optional, Dict
from tqdm import tqdm

import torch
import torch.nn.functional as F
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.amp import GradScaler

from configs import TrainingConfig
from training_stages import get_kd_alpha
from checkpoint_utils import save_checkpoint
from evaluation import Evaluator
from utils import compute_token_kd_loss, compute_encoder_kd_loss
from train_utils import (
    log_sample_predictions,
    log_training_metrics,
    build_periodic_train_metrics,
    log_checkpoint_reason,
    log_model_info_before_checkpoint,
    run_periodic_evaluation_with_logging,
)


logger = logging.getLogger(__name__)


def count_valid_tokens(labels: torch.Tensor) -> int:
    """Count non-padding tokens (tokens != -100) in labels."""
    return (labels != -100).sum().item()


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
        stage_steps: Optional dict with stage lengths {"A": int, "B": int, "C": int}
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
        stage_steps: Optional[dict[str, int]] = None,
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
        self.stage_steps = stage_steps or {}
        if not self.stage_steps:
            logger.warning("Stage steps not provided; KD alpha will fall back to per-stage schedule.")
        self.total_training_steps = sum(self.stage_steps.values()) if self.stage_steps else 0
        
        self.use_amp = getattr(config, "use_amp", True) and torch.cuda.is_available()
        amp_dtype_str = getattr(config, "amp_dtype", "bf16")
        if amp_dtype_str == "bf16":
            self.amp_dtype = torch.bfloat16
        elif amp_dtype_str == "fp16":
            self.amp_dtype = torch.float16
        else:
            logger.warning(f"Unknown amp_dtype: {amp_dtype_str}, defaulting to bfloat16")
            self.amp_dtype = torch.bfloat16
        self.scaler = ShardedGradScaler('cuda') if self.use_amp and self.config.use_fsdp  else GradScaler(enabled=self.use_amp)
        
        # Training state
        self.global_step = 0  # Number of optimizer updates (effective training steps)
        self.dataloader_iter = iter(train_dataloader)
        
        # Calculate steps per epoch for epoch-based checkpointing
        self.num_update_steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
        if self.num_update_steps_per_epoch == 0:
            logger.warning("num_update_steps_per_epoch is 0, epoch-based checkpointing will be disabled")
        
        # Setup evaluator
        self.evaluator = None
        if self.config.eval_steps > 0:
            if processor is not None and feature_extractor is not None:
                self.evaluator = Evaluator(
                    model=self.model,
                    processor=processor,
                    feature_extractor=feature_extractor,
                    config=config,
                    rank=rank,
                )
                logger.info("Evaluator initialized")
            else:
                logger.warning("Evaluator not initialized because processor or feature extractor is not available")
        else:
            logger.info("Evaluator not initialized because eval_steps is 0")
        
        
        logger.info(f"Trainer initialized (AMP={self.use_amp}, rank={rank})")

    def _apply_weight_decay_schedule(self):
        """Linearly decay weight decay from initial value to configured final value."""
        if not getattr(self.config, "use_weight_decay_schedule", True):
            return
        if self.total_training_steps <= 0:
            return

        current_step = min(self.global_step + 1, self.total_training_steps)
        progress = current_step / float(self.total_training_steps)
        target_wd = float(getattr(self.config, "weight_decay_end", 0.0))
        for group in self.optimizer.param_groups:
            initial_wd = group.get("initial_weight_decay", group.get("weight_decay", 0.0))
            group["weight_decay"] = initial_wd + (target_wd - initial_wd) * progress
    
    def _get_next_batch(self):
        """Get next batch from dataloader, cycling if needed"""
        try:
            batch = next(self.dataloader_iter)
        except StopIteration:
            self.dataloader_iter = iter(self.train_dataloader)
            batch = next(self.dataloader_iter)
        
        batch = {k: v.cuda() if torch.is_tensor(v) else v for k, v in batch.items()}
        return batch

    def _log_sample_predictions(self, batch, audio_logits, step_in_stage: int):
        """Log reference vs predicted tokens and top vocab stats for one sample"""
        log_sample_predictions(batch=batch, audio_logits=audio_logits, step_in_stage=step_in_stage, processor=self.processor)
    
    def _get_kd_alpha_values(self, stage: str, step_in_stage: int, total_steps_in_stage: int):
        """Get KD alpha values for token and encoder KD"""
        token_kd_alpha = 0.0
        encoder_kd_alpha = 0.0
        
        if self.config.use_kd and self.config.use_token_kd:
            token_kd_alpha = get_kd_alpha(
                self.config,
                stage,
                step_in_stage,
                total_steps_in_stage,
                global_step=self.global_step,
                stage_steps=self.stage_steps,
            )
        
        if self.config.use_kd and self.config.use_encoder_kd:
            encoder_kd_alpha = self.config.encoder_kd_alpha
        
        return token_kd_alpha, encoder_kd_alpha
    
    def _forward_teacher_model(self, batch):
        """Forward pass through teacher model"""
        if not self.config.use_kd or self.teacher_model is None:
            return None
        if not self.config.use_token_kd and not self.config.use_encoder_kd:
            return None
        
        teacher_input_ids = batch["text_input_pivot_ids"]
        teacher_attention_mask = batch["text_pivot_attention_mask"]
        
        with torch.no_grad():
            with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
                teacher_outputs = self.teacher_model(
                    input_ids=teacher_input_ids,
                    attention_mask=teacher_attention_mask,
                    decoder_input_ids=batch.get("decoder_input_ids"),
                    decoder_attention_mask=batch.get("decoder_attention_mask")
                )
        
        return teacher_outputs
    
    def _forward_student_model(self, batch):
        """Forward pass through student model"""
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
            outputs = self.model(
                input_features=batch["audio_input_features"],
                attention_mask=batch["audio_attention_mask"],
                decoder_input_ids=batch.get("decoder_input_ids"),
                decoder_attention_mask=batch.get("decoder_attention_mask"),
            )
        return outputs
    
    def _compute_token_kd_loss(
        self, teacher_outputs, student_logits, labels, device, tau_dkd=1.0, tau_dtkd=1.0
    ):
        """Token-level DKD (+ optional DTKD); hyperparameters from ``TrainingConfig``."""
        if not self.config.use_token_kd:
            return torch.tensor(0.0, device=device), 1, {}
        if teacher_outputs is None:
            return torch.tensor(0.0, device=device), 1, {}
        
        text_pivot_logits = teacher_outputs.logits
        # Mask first token when computing KD loss cuz it's is language token tag
        labels_for_kd = labels.clone()
        labels_for_kd[:, 0] = -100
        
        token_kd_loss, n_valid_tokens, kd_stats = compute_token_kd_loss(
            text_pivot_logits,
            student_logits,
            labels_for_kd,
            tau_dkd=tau_dkd,
            tau_dtkd=tau_dtkd,
            alpha=self.config.dkd_alpha,
            beta=self.config.dkd_beta,
            beta_adaptive=self.config.dkd_beta_adaptive,
            beta_min=self.config.dkd_beta_min,
            beta_max=self.config.dkd_beta_max,
            dtkd_weight=self.config.dtkd_weight,
            reduction="mean",
            return_kd_stats=self.config.return_kd_stats,
        )
        return token_kd_loss, n_valid_tokens, kd_stats
    
    def _compute_encoder_kd_loss(self, teacher_outputs, student_outputs, step_in_stage, device):
        """Compute encoder-level knowledge distillation loss"""
        if not self.config.use_encoder_kd or teacher_outputs is None:
            return torch.tensor(0.0, device=device)
        
        # Detach teacher hidden states to avoid computing gradients
        teacher_hidden_states = teacher_outputs.encoder_last_hidden_state.detach()
        teacher_attention_mask = teacher_outputs.encoder_attention_mask.detach()
        student_hidden_states = student_outputs.encoder_last_hidden_state
        student_attention_mask = student_outputs.encoder_attention_mask
        
        # Mean pooling with attention mask (only compute on valid tokens)
        encoder_kd_loss = compute_encoder_kd_loss(
            teacher_hidden_states=teacher_hidden_states,
            student_hidden_states=student_hidden_states,
            labels_attention_mask=teacher_attention_mask,
            audio_attention_mask=student_attention_mask,
            reduction="mean",
        )
        
        # Log encoder KD loss periodically
        if self.rank == 0 and step_in_stage % 50 == 0:
            encoder_kd_alpha = self.config.encoder_kd_alpha
            logger.debug(
                f"[Encoder KD] Step {step_in_stage}: loss={encoder_kd_loss.item():.6f}, "
                f"alpha={encoder_kd_alpha:.3f}, weighted={encoder_kd_alpha * encoder_kd_loss.item():.6f}"
            )
        
        return encoder_kd_loss
    
    def _compute_total_loss(
        self, ce_loss, token_kd_loss, encoder_kd_loss, 
        token_kd_alpha, encoder_kd_alpha, n_valid_tokens
    ):
        """Compute total loss combining CE, token KD, and encoder KD.
        
        NOTE: We do NOT divide by gradient_accumulation_steps here anymore.
        Instead, we track total valid tokens across accumulation steps and 
        normalize at the end. This fixes the gradient accumulation bug 
        described at https://unsloth.ai/blog/gradient
        
        The CE loss from the model uses reduction='mean', which normalizes by
        the number of valid tokens in THIS mini-batch. To get correct gradients
        when accumulating, we need to:
        1. Multiply back by n_valid_tokens to get sum of losses
        2. Accumulate these sums across all mini-batches
        3. Divide by total valid tokens at the end
        """
        total_loss = (
            self.config.weight_ce * ce_loss +
            token_kd_alpha * token_kd_loss +
            encoder_kd_alpha * encoder_kd_loss
        )
        return total_loss
    
    def _training_step(
        self, batch, stage: str, step_in_stage: int, total_steps_in_stage: int,
        total_tokens_in_ga_cycle: int = None
    ):
        """
        Perform one training step.
        
        Args:
            batch: Input batch
            stage: Current training stage
            step_in_stage: Current step within the stage
            total_steps_in_stage: Total steps in this stage
            total_tokens_in_ga_cycle: Total valid tokens across all mini-batches in this
                                      gradient accumulation cycle. Required for correct
                                      gradient scaling.
        
        Returns:
            Dictionary with loss components and n_valid_tokens for proper normalization
        """
        # Get KD alpha values
        token_kd_alpha, encoder_kd_alpha = self._get_kd_alpha_values(
            stage, step_in_stage, total_steps_in_stage
        )
        
        # Count valid tokens in this batch for gradient accumulation
        labels = batch["labels"]
        n_valid_tokens = count_valid_tokens(labels)
        
        # Forward pass through teacher model (if KD is enabled)
        teacher_outputs = self._forward_teacher_model(batch)
        
        student_outputs = self._forward_student_model(batch)
        audio_logits = student_outputs.logits

        label_smoothing = float(getattr(self.config, "label_smoothing", 0.0) or 0.0)
        vocab_size = audio_logits.size(-1)
        ce_loss = F.cross_entropy(
            audio_logits.reshape(-1, vocab_size),
            labels.reshape(-1),
            ignore_index=-100,
            reduction="mean",
            label_smoothing=label_smoothing,
        )
        
        device = ce_loss.device
        token_kd_loss, _, kd_stats = self._compute_token_kd_loss(
            teacher_outputs,
            audio_logits,
            labels,
            device,
            tau_dkd=self.config.tau_dkd,
            tau_dtkd=self.config.tau_dtkd,
        )
        encoder_kd_loss = self._compute_encoder_kd_loss(
            teacher_outputs, student_outputs, step_in_stage, device
        )
        
        # Compute total loss (NOT divided by gradient_accumulation_steps)
        loss = self._compute_total_loss(
            ce_loss, token_kd_loss, encoder_kd_loss,
            token_kd_alpha, encoder_kd_alpha, n_valid_tokens
        )

        # GRADIENT ACCUMULATION FIX (Unsloth method):
        # 
        # Problem: CrossEntropyLoss with reduction='mean' divides by n_valid_tokens
        # in each mini-batch. When mini-batches have different sequence lengths,
        # naive gradient accumulation gives incorrect results because:
        #   Naive:  L = (1/G) * Σ(Li/mi)  ≠  Σ Li / Σ mi  (correct full batch)
        #
        # Correct approach: Weight each mini-batch by its proportion of total tokens.
        # If we have total_tokens_in_ga_cycle from pre-scanning, we can scale correctly:
        #   loss_scaled = loss * (n_valid_tokens / total_tokens_in_ga_cycle)
        #
        # This ensures: Σ loss_scaled = Σ (Li/mi * mi/M) = Σ Li / M = correct loss
        # where M = total_tokens_in_ga_cycle
        if total_tokens_in_ga_cycle is not None and total_tokens_in_ga_cycle > 0:
            loss_scaled = loss * (n_valid_tokens / total_tokens_in_ga_cycle)
        else:
            loss_scaled = loss / self.config.gradient_accumulation_steps
        
        if self.rank == 0 and step_in_stage % 50 == 0:
            self._log_sample_predictions(batch, audio_logits, step_in_stage)
        
        if self.use_amp and self.scaler is not None:
            self.scaler.scale(loss_scaled).backward()
        else:
            loss_scaled.backward()
        
        return {
            "loss": loss.item(),
            "ce_loss": ce_loss.item() if ce_loss is not None else 0.0,
            "token_kd_loss": token_kd_loss.item() if token_kd_loss is not None else 0.0,
            "encoder_kd_loss": encoder_kd_loss.item() if (self.config.use_encoder_kd and encoder_kd_loss.item() > 0) else 0.0,
            "token_kd_alpha": token_kd_alpha,
            "encoder_kd_alpha": encoder_kd_alpha,
            "n_valid_tokens": n_valid_tokens,
            "dynamic_kd_stats": kd_stats,
        }
    
    
    def _optimizer_step(self):
        """Perform optimizer step with gradient clipping"""
        if self.use_amp and self.scaler is not None:
            self.scaler.unscale_(self.optimizer)

        if self.config.max_grad_norm > 0:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
        
        if self.use_amp and self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            self.optimizer.step()
        
        self.scheduler.step()

        self._apply_weight_decay_schedule()
        
        self.optimizer.zero_grad(set_to_none=True)

    def _log_metrics(self, metrics: dict, stage: str, step_in_stage: int):
        """Log training metrics"""
        log_training_metrics(
            metrics=metrics,
            stage=stage,
            step_in_stage=step_in_stage,
            global_step=self.global_step,
            scheduler=self.scheduler,
            rank=self.rank,
            use_wandb=self.config.use_wandb,
        )
    
    def _should_save_checkpoint(self, step_in_stage: int, num_steps: int, global_step: int) -> bool:
        if step_in_stage == num_steps:
            return True
        if global_step % self.config.save_steps == 0:
            return True
        if self.num_update_steps_per_epoch > 0 and global_step > 0:
            if global_step % self.num_update_steps_per_epoch == 0:
                return True
        return False

    
    def _log_model_info_before_checkpoint(self, stage: str, step_in_stage: int):
        """Log trainable parameters and key model state dict keys before saving checkpoint"""
        log_model_info_before_checkpoint(
            model=self.model,
            stage=stage,
            step_in_stage=step_in_stage,
            rank=self.rank,
        )
    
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
            Dictionary with evaluation metrics (BLEU scores, chrF++, etc.)
        """
        if self.evaluator is None:
            logger.warning("Evaluator not initialized, skipping evaluation")
            return {}
        
        logger.info(f"\n{'='*70}")
        logger.info(f"Running evaluation on {eval_dataset_path}")
        logger.info(f"{'='*70}")
        
        metrics = self.evaluator.evaluate(
            eval_dataset_path=eval_dataset_path,
            audio_col=getattr(self.config, 'eval_audio_col', 'source'),
            vie_col=getattr(self.config, 'vie_col', 'Tiếng Việt'),
            eng_col=getattr(self.config, 'eng_col', 'Tiếng Anh'),
            batch_size=self.config.eval_batch_size,
            beam_size=beam_size,
            max_samples=max_samples,
            stage=stage,
            global_step=self.global_step,
        )
        
        return metrics
    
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
        
        total_loss = 0.0
        total_ce_loss = 0.0
        total_token_kd_loss = 0.0
        total_encoder_kd_loss = 0.0
        total_valid_tokens_log = 0
        
        logger.info(f"Starting Stage {stage} training for {num_steps} steps")
        
        last_log_time = time.time()
        # num_steps is the number of optimizer updates, so we need to iterate
        # num_steps * gradient_accumulation_steps times to get num_steps updates
        total_iterations = num_steps * self.config.gradient_accumulation_steps
        ga_steps = self.config.gradient_accumulation_steps
        
        pbar = tqdm(total=total_iterations, desc=f"Stage {stage}", disable=self.rank != 0, dynamic_ncols=True)
        for iteration in range(1, total_iterations + 1):
            # Calculate step_in_stage based on optimizer updates (aligned with global_step)
            step_in_stage = (iteration - 1) // ga_steps + 1
            
            # Determine position within gradient accumulation cycle (1 to ga_steps)
            ga_position = ((iteration - 1) % ga_steps) + 1
            is_first_in_ga_cycle = (ga_position == 1)
            is_last_in_ga_cycle = (ga_position == ga_steps)
            
            # GRADIENT ACCUMULATION FIX (Unsloth method):
            # Pre-fetch all batches in this GA cycle to compute total tokens BEFORE backward
            if is_first_in_ga_cycle:
                ga_batches = []
                ga_token_counts = []
                for _ in range(ga_steps):
                    batch = self._get_next_batch()
                    ga_batches.append(batch)
                    ga_token_counts.append(count_valid_tokens(batch["labels"]))
                total_tokens_in_ga_cycle = sum(ga_token_counts)
            
            # Get the batch for this iteration (already pre-fetched)
            batch = ga_batches[ga_position - 1]
            
            loss_dict = self._training_step(
                batch, stage, step_in_stage, num_steps,
                total_tokens_in_ga_cycle=total_tokens_in_ga_cycle
            )
            
            n_valid_tokens = loss_dict.get('n_valid_tokens', 1)
            
            total_loss += loss_dict['loss'] * n_valid_tokens
            total_ce_loss += loss_dict['ce_loss'] * n_valid_tokens
            total_token_kd_loss += loss_dict['token_kd_loss'] * n_valid_tokens
            total_encoder_kd_loss += loss_dict['encoder_kd_loss'] * n_valid_tokens
            total_valid_tokens_log += n_valid_tokens
            
            if is_last_in_ga_cycle:
                self._optimizer_step()
                self.global_step += 1
            
            if self.rank == 0:
                pbar.update(1)
            
            if (step_in_stage % self.config.logging_steps == 0 and 
                iteration % self.config.gradient_accumulation_steps == 0):
                avg_metrics, current_time = build_periodic_train_metrics(
                    total_loss=total_loss,
                    total_ce_loss=total_ce_loss,
                    total_token_kd_loss=total_token_kd_loss,
                    total_encoder_kd_loss=total_encoder_kd_loss,
                    total_valid_tokens_log=total_valid_tokens_log,
                    loss_dict=loss_dict,
                    logging_steps=self.config.logging_steps,
                    num_steps=num_steps,
                    step_in_stage=step_in_stage,
                    last_log_time=last_log_time,
                )
                self._log_metrics(avg_metrics, stage, step_in_stage)
                if self.rank == 0:
                    pbar.set_postfix({
                        'loss': f"{avg_metrics['loss']:.4f}",
                        'it/s': f"{avg_metrics['steps_per_sec']:.2f}",
                        'ETA': avg_metrics['eta_str']
                    })
                
                last_log_time = current_time
                total_loss = 0.0
                total_ce_loss = 0.0
                total_token_kd_loss = 0.0
                total_encoder_kd_loss = 0.0
                total_valid_tokens_log = 0
            
            if (self._should_save_checkpoint(step_in_stage, num_steps, self.global_step) and 
                iteration % self.config.gradient_accumulation_steps == 0):
                self._log_model_info_before_checkpoint(stage, step_in_stage)
                
                current_epoch = 0
                is_epoch_boundary = False
                if self.num_update_steps_per_epoch > 0:
                    current_epoch = self.global_step // self.num_update_steps_per_epoch
                    is_epoch_boundary = (self.global_step % self.num_update_steps_per_epoch == 0)
                
                log_checkpoint_reason(
                    rank=self.rank,
                    is_epoch_boundary=is_epoch_boundary,
                    current_epoch=current_epoch,
                    step_in_stage=step_in_stage,
                    num_steps=num_steps,
                    stage=stage,
                    global_step=self.global_step,
                )
                
                save_checkpoint(
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch=current_epoch,
                    step=step_in_stage,
                    config=self.config,
                    rank=self.rank,
                    scaler=self.scaler.state_dict() if self.scaler is not None else None,
                    stage=stage,
                    global_step=self.global_step,
                    dataloader=self.train_dataloader,
                )
            
            # Run periodic evaluation (only on rank 0)
            # IMPORTANT: only evaluate on optimizer-step boundaries.
            # Otherwise, `global_step` can stay the same across multiple micro-iterations
            # inside a gradient-accumulation cycle, causing evaluation to run multiple times
            # for the same `global_step`.
            if is_last_in_ga_cycle and self._should_run_evaluation() and self.rank == 0:
                eval_metrics = run_periodic_evaluation_with_logging(
                    run_evaluation_fn=self.run_evaluation,
                    config=self.config,
                    stage=stage,
                    global_step=self.global_step,
                    rank=self.rank,
                )
                if getattr(self.config, "save_best_checkpoints", False) and eval_metrics:
                    current_epoch = 0
                    if self.num_update_steps_per_epoch > 0:
                        current_epoch = self.global_step // self.num_update_steps_per_epoch
                    save_checkpoint(
                        self.model,
                        self.optimizer,
                        self.scheduler,
                        epoch=current_epoch,
                        step=step_in_stage,
                        config=self.config,
                        rank=self.rank,
                        scaler=self.scaler.state_dict() if self.scaler is not None else None,
                        stage=stage,
                        global_step=self.global_step,
                        dataloader=self.train_dataloader,
                        eval_metrics=eval_metrics,
                    )
        
        if self.rank == 0:
            pbar.close()
        
        logger.info(f"✓ Completed Stage {stage} ({num_steps} steps)")
        
        return self.global_step
