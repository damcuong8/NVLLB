"""Main training loop."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Optional, Dict, Any
import logging


class Trainer:
    """Training manager for S2TT."""
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        train_loader: DataLoader,
        valid_loader: Optional[DataLoader],
        checkpoint_manager: Any,
        device: torch.device,
        config: Any,
        logger: logging.Logger,
        wandb_logger: Any = None,
        rank: int = 0,
        world_size: int = 1,
        beam_search_generator: Any = None,
        tokenizer: Any = None,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.train_loader = train_loader
        self.valid_loader = valid_loader
        self.checkpoint_manager = checkpoint_manager
        self.device = device
        self.config = config
        self.logger = logger
        self.wandb_logger = wandb_logger
        self.rank = rank
        self.world_size = world_size
        self.is_main = (rank == 0)
        self.beam_search_generator = beam_search_generator
        self.tokenizer = tokenizer
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = 0.0
        self.encoder_unfrozen = False
        
        # Config shortcuts
        self.gradient_accumulation_steps = config.training.gradient_accumulation_steps
        self.max_grad_norm = config.training.max_grad_norm
        self.log_every_n_steps = config.training.log_every_n_steps
        self.save_every_n_steps = config.training.save_every_n_steps
        self.validate_every_n_steps = config.training.validate_every_n_steps
        self.validate_after_n_steps = config.training.validate_after_n_steps
        
        # Encoder freezing
        self.freeze_encoder = getattr(config.training, 'freeze_encoder', False)
        self.freeze_encoder_steps = getattr(config.training, 'freeze_encoder_steps', 0)
        
        # Epoch-based checkpointing
        self.save_every_n_epochs = getattr(config.training, 'save_every_n_epochs', None)
        
        # Mixed precision
        self.use_amp = config.training.mixed_precision is not None
        self.scaler = torch.cuda.amp.GradScaler() if self.use_amp else None
        self.amp_dtype = {
            'bf16': torch.bfloat16,
            'fp16': torch.float16,
        }.get(config.training.mixed_precision, torch.float32)
    
    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        """Run validation with optional BLEU computation."""
        self.model.eval()
        self.criterion.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        all_hypotheses = []
        all_references = []
        
        for batch in tqdm(self.valid_loader, desc="Validation", disable=not self.is_main):
            batch = self._move_batch_to_device(batch)
            
            with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                loss_dict = self.criterion(self.model, batch)
                loss = loss_dict['loss']
            
            total_loss += loss.item()
            num_batches += 1
            
            # Generate hypotheses if beam search available
            if self.beam_search_generator is not None and self.tokenizer is not None:
                try:
                    # Get base model (unwrap DDP/FSDP if needed)
                    base_model = self.model.module if hasattr(self.model, 'module') else self.model
                    
                    # Get decoder inputs for beam search
                    # model.forward with return_decoder_inputs=True returns:
                    # (decoder_context_inputs, decoder_context_seq_lens, audio_embeddings)
                    decoder_context_inputs, decoder_context_seq_lens, audio_embeddings = base_model(
                        batch, return_decoder_inputs=True
                    )
                    
                    # Generate hypotheses
                    # decoder_context_inputs: List[Tensor] 
                    # decoder_context_seq_lens: List[List[int]]
                    # audio_embeddings: List[ModalityInput]
                    hyp_seqs, hyp_lens = self.beam_search_generator.generate_hypotheses(
                        decoder_context_inputs=decoder_context_inputs,
                        decoder_context_seq_lens=decoder_context_seq_lens,
                        audio_embeddings=audio_embeddings,
                        batch=batch,
                    )
                    
                    # Decode
                    text_decoder = self.tokenizer.create_decoder(skip_special_tokens=True)
                    for i in range(len(hyp_lens)):
                        hyp_text = text_decoder(hyp_seqs[i][:hyp_lens[i]])
                        all_hypotheses.append(hyp_text)
                    
                    # Get references
                    if hasattr(batch, 'example') and 'target_text' in batch.example:
                        all_references.extend(batch.example['target_text'])
                except Exception as e:
                    if num_batches == 1:  # Only log once
                        import traceback
                        self.logger.warning(f"Beam search failed: {e}\n{traceback.format_exc()}")
        
        metrics = {'loss': total_loss / max(num_batches, 1)}
        
        # Compute BLEU if we generated hypotheses
        if all_hypotheses and all_references and len(all_hypotheses) == len(all_references):
            try:
                from utils.metrics import compute_bleu, compute_chrf
                metrics['bleu'] = compute_bleu(all_hypotheses, all_references)
                metrics['chrf'] = compute_chrf(all_hypotheses, all_references)
            except Exception as e:
                self.logger.warning(f"Failed to compute metrics: {e}")
        
        return metrics
    
    def train(self, max_steps: int):
        """Main training loop based on max_steps.
        
        Args:
            max_steps: Total number of optimizer steps to train for
        """
        self.logger.info(f"Starting training for {max_steps} steps")
        
        while self.global_step < max_steps:
            self.epoch += 1
            should_stop = self._train_epoch_steps(max_steps)
            
            if self.is_main:
                self.logger.info(f"Epoch {self.epoch} completed. Global step: {self.global_step}/{max_steps}")
            
            # Save checkpoint at end of epoch if configured
            if self.save_every_n_epochs is not None and self.epoch % self.save_every_n_epochs == 0:
                if self.is_main:
                    self.logger.info(f"Saving checkpoint at end of epoch {self.epoch}")
                    self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        step=self.global_step,
                        epoch=self.epoch,
                        best_metric=self.best_metric,
                    )
            
            if should_stop:
                break
        
        if self.is_main:
            self.logger.info("Training completed!")
            # Save final checkpoint
            self.checkpoint_manager.save_checkpoint(
                model=self.model,
                optimizer=self.optimizer,
                scheduler=self.scheduler,
                step=self.global_step,
                epoch=self.epoch,
                best_metric=self.best_metric,
            )
    
    def _get_batch_num_tokens(self, batch) -> int:
        """Get number of target tokens in a batch (excluding padding)."""
        if hasattr(batch, 'target_seq_lens'):
            # Seq2SeqBatch from fairseq2
            seq_lens = batch.target_seq_lens
            if isinstance(seq_lens, list):
                return sum(seq_lens)
            else:
                return seq_lens.sum().item()
        return 0
    
    def _train_epoch_steps(self, max_steps: int) -> bool:
        """Train one epoch, stopping early if max_steps reached.
        
        Uses correct gradient accumulation by scaling loss according to
        the proportion of tokens in each mini-batch relative to the total
        tokens in the accumulation window.
        
        Returns:
            True if max_steps reached, False otherwise
        """
        self.model.train()
        self.criterion.train()
        
        # Collect batches into accumulation windows
        accumulation_window = []
        accumulated_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}", disable=not self.is_main)
        
        for batch_idx, batch in enumerate(pbar):
            if self.global_step >= max_steps:
                return True
            
            # Move batch to device
            batch = self._move_batch_to_device(batch)
            
            # Collect batch into accumulation window
            accumulation_window.append(batch)
            
            # Process accumulation window when full
            if len(accumulation_window) == self.gradient_accumulation_steps:
                # Pre-compute total tokens in this window
                window_tokens = [self._get_batch_num_tokens(b) for b in accumulation_window]
                total_tokens = sum(window_tokens)
                
                # Forward and backward for each batch in window
                for i, (window_batch, batch_tokens) in enumerate(zip(accumulation_window, window_tokens)):
                    # Scale factor: proportion of tokens in this batch
                    if total_tokens > 0:
                        scale = batch_tokens / total_tokens
                    else:
                        scale = 1.0 / self.gradient_accumulation_steps
                    
                    # Forward pass with automatic mixed precision
                    with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                        loss_dict = self.criterion(self.model, window_batch)
                        loss = loss_dict['loss']
                        
                        # Scale loss by token proportion (correct gradient accumulation)
                        scaled_loss = loss * scale
                    
                    # Backward pass
                    if self.use_amp:
                        self.scaler.scale(scaled_loss).backward()
                    else:
                        scaled_loss.backward()
                    
                    # Accumulate unscaled loss for logging
                    accumulated_loss += loss.item() * scale
                
                # Gradient clipping
                if self.use_amp:
                    self.scaler.unscale_(self.optimizer)
                if self.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
                
                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                self.optimizer.zero_grad()
                
                # LR scheduler step
                if self.scheduler is not None:
                    self.scheduler.step()
                
                self.global_step += 1
                
                # Check if we need to unfreeze encoder
                self._check_unfreeze_encoder()
                
                # Logging
                if self.global_step % self.log_every_n_steps == 0 and self.is_main:
                    current_lr = self.optimizer.param_groups[0]['lr']
                    metrics = {
                        'loss': accumulated_loss,
                        'lr': current_lr,
                        'step': self.global_step,
                        'epoch': self.epoch,
                    }
                    self._log_metrics(metrics, self.global_step, prefix="train")
                
                # Checkpointing by steps
                if self.save_every_n_steps and self.global_step % self.save_every_n_steps == 0 and self.is_main:
                    self.checkpoint_manager.save_checkpoint(
                        model=self.model,
                        optimizer=self.optimizer,
                        scheduler=self.scheduler,
                        step=self.global_step,
                        epoch=self.epoch,
                        best_metric=self.best_metric,
                    )
                
                # Validation
                if (self.global_step % self.validate_every_n_steps == 0 and 
                    self.global_step >= self.validate_after_n_steps and
                    self.valid_loader is not None and self.is_main):
                    val_metrics = self.validate()
                    self._log_metrics(val_metrics, self.global_step, prefix="valid")
                    
                    # Check if best (using BLEU if available, otherwise -loss)
                    current_metric = val_metrics.get('bleu', -val_metrics.get('loss', 0.0))
                    if current_metric > self.best_metric:
                        self.best_metric = current_metric
                        self.checkpoint_manager.save_checkpoint(
                            model=self.model,
                            optimizer=self.optimizer,
                            scheduler=self.scheduler,
                            step=self.global_step,
                            epoch=self.epoch,
                            best_metric=self.best_metric,
                            metrics=val_metrics,
                            is_best=True,
                        )
                    
                    self.model.train()
                
                # Update progress bar
                pbar.set_postfix({
                    'loss': accumulated_loss,
                    'step': self.global_step,
                })
                
                # Reset for next window
                accumulation_window = []
                accumulated_loss = 0.0
                
                if self.global_step >= max_steps:
                    return True
        
        # Handle remaining batches at end of epoch (partial window)
        if len(accumulation_window) > 0:
            window_tokens = [self._get_batch_num_tokens(b) for b in accumulation_window]
            total_tokens = sum(window_tokens)
            
            for window_batch, batch_tokens in zip(accumulation_window, window_tokens):
                if total_tokens > 0:
                    scale = batch_tokens / total_tokens
                else:
                    scale = 1.0 / len(accumulation_window)
                
                with torch.cuda.amp.autocast(enabled=self.use_amp, dtype=self.amp_dtype):
                    loss_dict = self.criterion(self.model, window_batch)
                    loss = loss_dict['loss']
                    scaled_loss = loss * scale
                
                if self.use_amp:
                    self.scaler.scale(scaled_loss).backward()
                else:
                    scaled_loss.backward()
                
                accumulated_loss += loss.item() * scale
            
            if self.use_amp:
                self.scaler.unscale_(self.optimizer)
            if self.max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            
            if self.use_amp:
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                self.optimizer.step()
            
            self.optimizer.zero_grad()
            
            if self.scheduler is not None:
                self.scheduler.step()
            
            self.global_step += 1
            self._check_unfreeze_encoder()
        
        return False
    
    def _move_batch_to_device(self, batch):
        """Move batch to device.
        
        Seq2SeqBatch uses source_seqs/target_seqs naming.
        Note: seq_lens are list[int], not tensors, so they don't need to be moved.
        """
        batch.to(self.device)
        return batch
    
    def _check_unfreeze_encoder(self):
        """Check and unfreeze encoder if step threshold reached."""
        if self.encoder_unfrozen:
            return
        
        if not self.freeze_encoder:
            return
        
        if self.freeze_encoder_steps <= 0:
            return
        
        if self.global_step >= self.freeze_encoder_steps:
            self._unfreeze_encoder()
            self.encoder_unfrozen = True
    
    def _unfreeze_encoder(self):
        """Unfreeze encoder parameters."""
        model = self.model
        # Handle DDP/FSDP wrapped models
        if hasattr(model, 'module'):
            model = model.module
        
        unfrozen_count = 0
        if hasattr(model, 'encoder'):
            for param in model.encoder.parameters():
                param.requires_grad = True
                unfrozen_count += param.numel()
        if hasattr(model, 'encoder_frontend'):
            for param in model.encoder_frontend.parameters():
                param.requires_grad = True
                unfrozen_count += param.numel()
        
        if self.is_main:
            self.logger.info(f"Step {self.global_step}: Unfrozen encoder ({unfrozen_count / 1e6:.2f}M parameters)")
    
    def _log_metrics(self, metrics: Dict[str, float], step: int, prefix: str = "train"):
        """Log metrics."""
        metrics_str = " | ".join([f"{k}: {v:.4f}" if isinstance(v, float) else f"{k}: {v}"
                                   for k, v in metrics.items()])
        self.logger.info(f"[{prefix}] Step {step} | {metrics_str}")
        
        if self.wandb_logger is not None:
            wandb_metrics = {f"{prefix}/{k}": v for k, v in metrics.items()}
            wandb_metrics['step'] = step
            self.wandb_logger.log(wandb_metrics)
