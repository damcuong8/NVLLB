#!/usr/bin/env python3
"""Main training script."""

import argparse
import sys
import torch
from pathlib import Path
from torch.utils.data import DataLoader

# Add parent dir to path
sys.path.insert(0, str(Path(__file__).parent))

from config.model_config import load_config
from data.dataset import S2TTDataset
from data.collator import S2TTCollator
from model.model_loader import load_model_and_tokenizer
from model.criterion import create_criterion
from training.optimizer import create_optimizer, create_lr_scheduler
from training.checkpoint import CheckpointManager
from training.trainer import Trainer
from training.fsdp_wrapper import wrap_model_with_fsdp
from evaluation.beam_search import create_beam_search_generator
from utils.logging_utils import setup_logger, setup_wandb
from utils.distributed import setup_distributed, cleanup_distributed, is_main_process


def freeze_encoder(model, logger=None):
    """Freeze encoder (wav2vec2) parameters."""
    frozen_count = 0
    if hasattr(model, 'encoder'):
        for param in model.encoder.parameters():
            param.requires_grad = False
            frozen_count += param.numel()
    if hasattr(model, 'encoder_frontend'):
        for param in model.encoder_frontend.parameters():
            param.requires_grad = False
            frozen_count += param.numel()
    if logger:
        logger.info(f"Frozen encoder: {frozen_count / 1e6:.2f}M parameters")


def unfreeze_encoder(model, logger=None):
    """Unfreeze encoder (wav2vec2) parameters."""
    unfrozen_count = 0
    if hasattr(model, 'encoder'):
        for param in model.encoder.parameters():
            param.requires_grad = True
            unfrozen_count += param.numel()
    if hasattr(model, 'encoder_frontend'):
        for param in model.encoder_frontend.parameters():
            param.requires_grad = True
            unfrozen_count += param.numel()
    if logger:
        logger.info(f"Unfrozen encoder: {unfrozen_count / 1e6:.2f}M parameters")


def main():
    # Parse arguments
    parser = argparse.ArgumentParser(description="Train S2TT model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--resume", type=str, default=None, help="Path to checkpoint to resume from")
    args = parser.parse_args()
    
    # Load config
    config = load_config(args.config)
    
    # Setup distributed
    rank, world_size, device = setup_distributed()
    is_main = is_main_process(rank)
    
    # Setup logger
    log_file = Path(config.training.checkpoint_dir) / "train.log" if is_main else None
    logger = setup_logger(name="train", log_file=log_file)
    
    if is_main:
        logger.info(f"Starting training with config: {args.config}")
        logger.info(f"Rank: {rank}, World size: {world_size}, Device: {device}")
    
    # Set random seed
    torch.manual_seed(config.system.seed + rank)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(config.system.seed + rank)
    
    # Load model and tokenizer
    model, tokenizer = load_model_and_tokenizer(
        model_name=config.model.name,
        device=device,
        checkpoint_path=config.model.load_from_checkpoint,
        tokenizer_name=config.data.tokenizer_name,
    )
    
    # Freeze encoder if configured
    if config.training.freeze_encoder:
        freeze_encoder(model, logger if is_main else None)
    
    # Activation checkpointing (gradient checkpointing) - reduces VRAM
    if config.training.activation_checkpointing:
        if is_main:
            logger.info("Enabling activation checkpointing")
        from utils.activation_checkpoint import apply_activation_checkpointing
        apply_activation_checkpointing(model)
    
    # torch.compile (PyTorch 2.0+)
    if config.training.compile:
        if is_main:
            logger.info(f"Compiling model with torch.compile (mode={config.training.compile_mode})")
        
        # Monkey-patch fairseq2's BatchLayout to avoid torch.compile conflict
        # BatchLayout.__init__ calls torch._dynamo.maybe_mark_dynamic which is not allowed during tracing
        try:
            from fairseq2.nn.batch_layout import BatchLayout
            original_init = BatchLayout.__init__
            
            @torch.compiler.disable
            def patched_init(self, *args, **kwargs):
                return original_init(self, *args, **kwargs)
            
            BatchLayout.__init__ = patched_init
            if is_main:
                logger.info("Patched BatchLayout.__init__ for torch.compile compatibility")
        except ImportError:
            if is_main:
                logger.warning("Could not patch BatchLayout - fairseq2 may not be installed")
        
        model = torch.compile(
            model,
            mode=config.training.compile_mode,
            fullgraph=config.training.fullgraph,
            dynamic=config.training.dynamic,
            backend=config.training.backend,
        )
        if is_main:
            logger.info("Model compiled with torch.compile")
    else:
        if is_main:
            logger.info("Model not compiled with torch.compile")
    
    # Wrap model for distributed training
    if world_size > 1:
        if config.fsdp.enabled:
            if is_main:
                logger.info("Using FSDP (Fully Sharded Data Parallel)")
            model = wrap_model_with_fsdp(
                model=model,
                config=config.fsdp,
                device=device,
            )
        else:
            if is_main:
                logger.info("Using DistributedDataParallel (DDP)")
            model = torch.nn.parallel.DistributedDataParallel(
                model,
                device_ids=[device.index] if device.type == 'cuda' else None,
            )
    
    # Create datasets
    if is_main:
        logger.info("Loading datasets...")
    
    # Get pad_idx from tokenizer
    pad_idx = tokenizer.vocab_info.pad_idx if hasattr(tokenizer, 'vocab_info') else 0
    
    train_dataset = S2TTDataset(
        csv_path=config.data.train_manifest,
        tokenizer=tokenizer,
        audio_col=config.data.columns.audio,
        target_text_col=config.data.columns.target_text,
        source_text_col=config.data.columns.source_text,
        sample_rate=config.data.sample_rate,
        normalize_audio=config.data.normalize_audio,
        min_audio_len=config.data.min_audio_len,
        max_audio_len=config.data.max_audio_len,
        max_audio_seconds=config.data.max_audio_seconds,
        audio_prefix=config.data.audio_prefix,
        use_cache=config.data.use_cache,
    )
    
    if is_main:
        logger.info(f"Train dataset size: {len(train_dataset)}")
    
    valid_dataset = None
    if config.data.valid_manifest:
        valid_dataset = S2TTDataset(
            csv_path=config.data.valid_manifest,
            tokenizer=tokenizer,
            audio_col=config.data.columns.audio,
            target_text_col=config.data.columns.target_text,
            source_text_col=config.data.columns.source_text,
            sample_rate=config.data.sample_rate,
            normalize_audio=config.data.normalize_audio,
            min_audio_len=config.data.min_audio_len,
            max_audio_len=config.data.max_audio_len,
            max_audio_seconds=config.data.max_audio_seconds,
            audio_prefix=config.data.audio_prefix,
            use_cache=config.data.use_cache,
        )
        if is_main:
            logger.info(f"Valid dataset size: {len(valid_dataset)}")
    
    # Create collator
    collator = S2TTCollator(pad_idx=pad_idx)
    
    # Create dataloaders
    train_sampler = None
    if world_size > 1:
        train_sampler = torch.utils.data.distributed.DistributedSampler(
            train_dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=config.data.shuffle,
        )
    
    train_loader = DataLoader(
        train_dataset,
        batch_size=config.data.batch_size,
        shuffle=(config.data.shuffle and train_sampler is None),
        sampler=train_sampler,
        num_workers=config.data.num_workers,
        collate_fn=collator,
        pin_memory=True,
    )
    
    valid_loader = None
    if valid_dataset is not None:
        valid_loader = DataLoader(
            valid_dataset,
            batch_size=config.data.batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            collate_fn=collator,
            pin_memory=True,
        )
    
    # Create criterion
    criterion = create_criterion(pad_idx=pad_idx, label_smoothing=0.0)
    criterion = criterion.to(device)
    
    # Create optimizer
    optimizer = create_optimizer(
        model,
        optimizer_config=vars(config.training.optimizer),
    )
    
    # Compute total training steps
    steps_per_epoch = len(train_loader) // config.training.gradient_accumulation_steps
    if config.training.max_steps is not None:
        num_training_steps = config.training.max_steps
    else:
        num_training_steps = steps_per_epoch * config.training.num_epochs
    
    if is_main:
        logger.info(f"Steps per epoch: {steps_per_epoch}")
        logger.info(f"Total training steps: {num_training_steps}")
    
    # Create LR scheduler
    scheduler = create_lr_scheduler(
        optimizer=optimizer,
        scheduler_config=vars(config.training.lr_scheduler),
        num_training_steps=num_training_steps,
    )
    
    # Setup wandb (only on main process)
    wandb_logger = None
    if is_main and config.training.wandb.enabled:
        wandb_logger = setup_wandb(
            config=vars(config),
            project=config.training.wandb.project,
            entity=config.training.wandb.entity,
            run_name=config.training.wandb.run_name,
        )
    
    # Create beam search generator for evaluation (optional)
    beam_search_generator = None
    if valid_loader is not None and is_main:
        try:
            if is_main:
                logger.info("Creating beam search generator for evaluation...")
            beam_search_generator = create_beam_search_generator(
                model=model.module if hasattr(model, 'module') else model,
                beam_size=config.evaluation.beam_size,
                max_generation_length=config.evaluation.max_generation_length,
                length_norm=config.evaluation.length_norm,
                compression_window=config.evaluation.compression_window,
                compression_threshold=config.evaluation.compression_threshold,
            )
        except Exception as e:
            logger.warning(f"Failed to create beam search generator: {e}")
            logger.warning("Validation will only compute loss (no BLEU)")
    
    # Create checkpoint manager
    checkpoint_manager = CheckpointManager(
        checkpoint_dir=config.training.checkpoint_dir,
        keep_last_n=config.training.keep_last_n_checkpoints,
        keep_best_n=config.training.save_best_n_checkpoints,
        save_model_only=config.training.save_model_only,
    )
    
    # Resume from checkpoint if provided
    if args.resume is not None:
        metadata = checkpoint_manager.load_checkpoint(
            checkpoint_path=args.resume,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
        )
        if is_main:
            logger.info(f"Resumed from step {metadata['step']}, epoch {metadata['epoch']}")
    
    # Create trainer
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        train_loader=train_loader,
        valid_loader=valid_loader,
        checkpoint_manager=checkpoint_manager,
        device=device,
        config=config,
        logger=logger,
        wandb_logger=wandb_logger,
        rank=rank,
        world_size=world_size,
        beam_search_generator=beam_search_generator,
        tokenizer=tokenizer,
    )
    
    # Start training
    if is_main:
        logger.info(f"Training for {num_training_steps} steps")
    try:
        trainer.train(max_steps=num_training_steps)
    except KeyboardInterrupt:
        if is_main:
            logger.info("Training interrupted by user")
    except Exception as e:
        logger.error(f"Training failed with error: {e}", exc_info=True)
        raise
    finally:
        cleanup_distributed()
    
    if is_main:
        logger.info("Training finished!")


if __name__ == "__main__":
    main()
