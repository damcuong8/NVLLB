"""
Trainer class for SeamlessM4T v2 curriculum learning
Extracted from train_kaggle.py for better modularity
"""

import logging
import os
import time
from typing import Optional, Dict
from tqdm import tqdm

import torch

from configs import TrainingConfig
from training_stages import get_kd_alpha
from checkpoint_utils import save_checkpoint
from evaluation import Evaluator
from utils import compute_token_kd_loss, compute_encoder_kd_loss
from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler
from torch.amp import GradScaler


logger = logging.getLogger(__name__)


def count_valid_tokens(labels: torch.Tensor) -> int:
    """Count non-padding tokens (tokens != -100) in labels."""
    return (labels != -100).sum().item()

import wandb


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
        
        # Setup AMP
        self.use_amp = getattr(config, "use_amp", True) and torch.cuda.is_available()
        amp_dtype_str = getattr(config, "amp_dtype", "bf16")
        # Convert string to torch.dtype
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

        except Exception as debug_error:
            logger.warning(f"Failed to log reference/predicted tokens: {debug_error}")
    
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
        
        # Clone tensors to prevent CUDA graph buffer overwrite when the
        # student model runs next with reduce-overhead compile mode.
        if teacher_outputs is not None:
            if hasattr(teacher_outputs, 'logits') and teacher_outputs.logits is not None:
                teacher_outputs.logits = teacher_outputs.logits.clone()
            if hasattr(teacher_outputs, 'encoder_last_hidden_state') and teacher_outputs.encoder_last_hidden_state is not None:
                teacher_outputs.encoder_last_hidden_state = teacher_outputs.encoder_last_hidden_state.clone()
            if hasattr(teacher_outputs, 'encoder_attention_mask') and teacher_outputs.encoder_attention_mask is not None:
                teacher_outputs.encoder_attention_mask = teacher_outputs.encoder_attention_mask.clone()
        
        return teacher_outputs
    
    def _forward_student_model(self, batch):
        """Forward pass through student model"""
        with torch.amp.autocast('cuda', enabled=self.use_amp, dtype=self.amp_dtype):
            outputs = self.model(
                input_features=batch["audio_input_features"],
                labels=batch["labels"],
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
            return torch.tensor(0.0, device=device), 1
        if teacher_outputs is None:
            return torch.tensor(0.0, device=device), 1
        
        text_pivot_logits = teacher_outputs.logits
        # Mask first token when computing KD loss
        labels_for_kd = labels.clone()
        labels_for_kd[:, 0] = -100
        
        token_kd_loss, n_valid_tokens = compute_token_kd_loss(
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
        )
        return token_kd_loss, n_valid_tokens
    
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
            reduction="sum",
        )
        
        # Log encoder KD loss periodically
        if self.rank == 0 and step_in_stage % 100 == 0:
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
        try:
            # Get KD alpha values
            token_kd_alpha, encoder_kd_alpha = self._get_kd_alpha_values(
                stage, step_in_stage, total_steps_in_stage
            )
            
            # Count valid tokens in this batch for gradient accumulation fix
            labels = batch["labels"]
            n_valid_tokens = count_valid_tokens(labels)
            
            # Forward pass through teacher model (if KD is enabled)
            teacher_outputs = self._forward_teacher_model(batch)
            
            # Forward pass through student model
            student_outputs = self._forward_student_model(batch)
            ce_loss, audio_logits = student_outputs.loss, student_outputs.logits
            
            # Compute KD losses
            device = ce_loss.device
            token_kd_loss, _ = self._compute_token_kd_loss(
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
                # Correct scaling: weight by this batch's proportion of total tokens
                loss_scaled = loss * (n_valid_tokens / total_tokens_in_ga_cycle)
            else:
                # Fallback to naive approach if no pre-scan data
                loss_scaled = loss / self.config.gradient_accumulation_steps
            
            # Log sample predictions periodically
            if self.rank == 0 and step_in_stage % 20 == 0:
                self._log_sample_predictions(batch, audio_logits, step_in_stage)
            
            # Backward pass (use scaler if AMP)
            if self.use_amp and self.scaler is not None:
                self.scaler.scale(loss_scaled).backward()
            else:
                loss_scaled.backward()
            
            return {
                "loss": loss.item(),  # Original loss for logging (not scaled)
                "ce_loss": ce_loss.item() if ce_loss is not None else 0.0,
                "token_kd_loss": token_kd_loss.item() if token_kd_loss is not None else 0.0,
                "encoder_kd_loss": encoder_kd_loss.item() if (self.config.use_encoder_kd and encoder_kd_loss.item() > 0) else 0.0,
                "token_kd_alpha": token_kd_alpha,
                "encoder_kd_alpha": encoder_kd_alpha,
                "n_valid_tokens": n_valid_tokens,  # For tracking accumulation
            }
        
        except torch.cuda.OutOfMemoryError as e:
            logger.error(f"\n{'='*70}")
            logger.error(f"CUDA OUT OF MEMORY ERROR at step {self.global_step}")
            logger.error(f"{'='*70}")
            
            raise e
    
    
    def _optimizer_step(self):
        """Perform optimizer step with gradient clipping"""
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

        self._apply_weight_decay_schedule()
        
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
            f"Token KD: {metrics['token_kd_loss']:.4f} (α={metrics['token_kd_alpha']:.3f}) | "
            f"Encoder KD: {metrics['encoder_kd_loss']:.4f} (α={metrics['encoder_kd_alpha']:.3f})"
        )
        if current_lr is not None:
            log_msg += f" | LR: {current_lr:.2e}"
        
        logger.info(log_msg)

        # Log to wandb
        if self.config.use_wandb    :
            log_dict = {
                "train/loss": metrics['loss'],
                "train/ce_loss": metrics['ce_loss'],
                "train/token_kd_loss": metrics['token_kd_loss'],
                "train/encoder_kd_loss": metrics['encoder_kd_loss'],
                "train/token_kd_alpha": metrics['token_kd_alpha'],
                "train/encoder_kd_alpha": metrics['encoder_kd_alpha'],
                "train/stage": stage,
                "train/step_in_stage": step_in_stage,
                "train/global_step": self.global_step,
            }
            if current_lr is not None:
                log_dict["train/learning_rate"] = current_lr
            
            wandb.log(log_dict, step=self.global_step)
    
    def _should_save_checkpoint(self, step_in_stage: int, num_steps: int, global_step: int) -> bool:
        # Save at end of stage
        if step_in_stage == num_steps:
            return True
        # Save every save_steps
        if global_step % self.config.save_steps == 0:
            return True
        # Save at end of each epoch (if num_update_steps_per_epoch > 0)
        if self.num_update_steps_per_epoch > 0 and global_step > 0:
            if global_step % self.num_update_steps_per_epoch == 0:
                return True
        return False

    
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
        
        # Accumulators for logging
        total_loss = 0.0
        total_ce_loss = 0.0
        total_token_kd_loss = 0.0
        total_encoder_kd_loss = 0.0
        total_valid_tokens_log = 0  # For logging average loss per token
        
        logger.info(f"Starting Stage {stage} training for {num_steps} steps")
        
        # Timing accumulators
        last_log_time = time.time()
        stage_start_time = last_log_time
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
                # Collect all batches for this gradient accumulation cycle
                ga_batches = []
                ga_token_counts = []
                for _ in range(ga_steps):
                    batch = self._get_next_batch()
                    ga_batches.append(batch)
                    ga_token_counts.append(count_valid_tokens(batch["labels"]))
                total_tokens_in_ga_cycle = sum(ga_token_counts)
            
            # Get the batch for this iteration (already pre-fetched)
            batch = ga_batches[ga_position - 1]
            
            # Training step with correct token weighting
            loss_dict = self._training_step(
                batch, stage, step_in_stage, num_steps,
                total_tokens_in_ga_cycle=total_tokens_in_ga_cycle
            )
            
            # Track valid tokens for logging
            n_valid_tokens = loss_dict.get('n_valid_tokens', 1)
            
            # Accumulate losses (weighted by token count for correct averaging)
            total_loss += loss_dict['loss'] * n_valid_tokens
            total_ce_loss += loss_dict['ce_loss'] * n_valid_tokens
            total_token_kd_loss += loss_dict['token_kd_loss'] * n_valid_tokens
            total_encoder_kd_loss += loss_dict['encoder_kd_loss'] * n_valid_tokens
            total_valid_tokens_log += n_valid_tokens
            
            # Update weights on accumulation boundary
            if is_last_in_ga_cycle:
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
                
                # Average loss per token (correct normalization)
                avg_metrics = {
                    'loss': total_loss / max(total_valid_tokens_log, 1),
                    'ce_loss': total_ce_loss / max(total_valid_tokens_log, 1),
                    'token_kd_loss': total_token_kd_loss / max(total_valid_tokens_log, 1),
                    'encoder_kd_loss': total_encoder_kd_loss / max(total_valid_tokens_log, 1),
                    'token_kd_alpha': loss_dict['token_kd_alpha'],
                    'encoder_kd_alpha': loss_dict['encoder_kd_alpha'],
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
                
                # Reset accumulators
                total_loss = 0.0
                total_ce_loss = 0.0
                total_token_kd_loss = 0.0
                total_encoder_kd_loss = 0.0
                total_valid_tokens_log = 0
            
            # Save checkpoint (only save when we complete an optimizer step at checkpoint boundary)
            if (self._should_save_checkpoint(step_in_stage, num_steps, self.global_step) and 
                iteration % self.config.gradient_accumulation_steps == 0):
                # Log model info before saving checkpoint
                self._log_model_info_before_checkpoint(stage, step_in_stage)
                
                # Calculate current epoch from global_step
                current_epoch = 0
                is_epoch_boundary = False
                if self.num_update_steps_per_epoch > 0:
                    current_epoch = self.global_step // self.num_update_steps_per_epoch
                    is_epoch_boundary = (self.global_step % self.num_update_steps_per_epoch == 0)
                
                # Log checkpoint reason
                if self.rank == 0:
                    if is_epoch_boundary:
                        logger.info(f"💾 Saving checkpoint at end of epoch {current_epoch} (global_step={self.global_step})")
                    elif step_in_stage == num_steps:
                        logger.info(f"💾 Saving checkpoint at end of stage {stage} (global_step={self.global_step})")
                    else:
                        logger.info(f"💾 Saving checkpoint at save_steps boundary (global_step={self.global_step})")
                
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
                    global_step=self.global_step
                )
            
            # Run periodic evaluation (only on rank 0)
            # IMPORTANT: only evaluate on optimizer-step boundaries.
            # Otherwise, `global_step` can stay the same across multiple micro-iterations
            # inside a gradient-accumulation cycle, causing evaluation to run multiple times
            # for the same `global_step`.
            if is_last_in_ga_cycle and self._should_run_evaluation() and self.rank == 0:
                logger.info(f"\n{'='*70}")
                logger.info(f"Periodic evaluation at global step {self.global_step}")
                logger.info(f"{'='*70}")
                
                eval_paths = getattr(self.config, "eval_dataset_paths", None) or []
                if not eval_paths:
                    logger.warning("No eval_dataset_paths configured, skipping periodic evaluation")
                else:
                    combine_paths = getattr(self.config, "eval_combine_paths", True)
                    if combine_paths:
                        metrics = self.run_evaluation(
                            eval_dataset_path=eval_paths,
                            beam_size=self.config.eval_beam_size,
                            max_samples=self.config.eval_max_samples_periodic,
                            stage=f"{stage}_step{self.global_step}",
                        )
                        if self.config.use_wandb and metrics:
                            eval_log_dict = {}
                            ds_tag = f"combined_{len(eval_paths)}files"
                            for metric_name, metric_value in metrics.items():
                                wandb_key = f"eval/{ds_tag}/{metric_name.replace('-', '_')}"
                                eval_log_dict[wandb_key] = float(metric_value)
                            eval_log_dict["eval/stage"] = stage
                            eval_log_dict["eval/global_step"] = self.global_step
                            wandb.log(eval_log_dict, step=self.global_step)
                    else:
                        for eval_path in eval_paths:
                            metrics = self.run_evaluation(
                                eval_dataset_path=eval_path,
                                beam_size=self.config.eval_beam_size,
                                max_samples=self.config.eval_max_samples_periodic,
                                stage=f"{stage}_step{self.global_step}",
                            )
                            # Log evaluation metrics to wandb
                            if self.config.use_wandb and metrics:
                                eval_log_dict = {}
                                ds_tag = os.path.splitext(os.path.basename(eval_path))[0]
                                for metric_name, metric_value in metrics.items():
                                    wandb_key = f"eval/{ds_tag}/{metric_name.replace('-', '_')}"
                                    eval_log_dict[wandb_key] = float(metric_value)
                                eval_log_dict["eval/stage"] = stage
                                eval_log_dict["eval/global_step"] = self.global_step
                                wandb.log(eval_log_dict, step=self.global_step)
        
        if self.rank == 0:
            pbar.close()
        
        logger.info(f"✓ Completed Stage {stage} ({num_steps} steps)")
        
        return self.global_step

