"""
Single GPU training script for SeamlessM4T v2
Simplified version of train_kaggle.py without distributed training
Uses CurriculumTrainer from trainer.py
"""

import os
import logging
import torch
from torchdata.stateful_dataloader import StatefulDataLoader
import argparse

# Import modules
from configs import TrainingConfig
from datasets import (
    ViBaSpeechToTextDataset,
    DataCollatorSpeechToText
)
from model_utils import (
    load_pretrained_model,
    _enable_gradient_checkpointing
)
from optimizer_utils import create_optimizer, add_new_param_groups_to_optimizer
from scheduler_utils import create_cosine_scheduler, get_current_lr_multiplier
from curriculum_stages import setup_stage_a, setup_stage_b, setup_stage_c
from checkpoint_utils import save_checkpoint, resume_training_state, load_checkpoint
from train_utils import (
    find_latest_checkpoint,
    load_env_file,
    setup_logging,
    set_seed,
    seed_worker,
    init_wandb_if_enabled,
    finish_wandb_if_enabled,
)
from trainer import CurriculumTrainer
from transformers import (
    SeamlessM4TFeatureExtractor,
    AutoProcessor,
)

import yaml

logger = logging.getLogger(__name__)

os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
torch.set_float32_matmul_precision("highest")

def main(config: TrainingConfig | None = None):
    """Main training function for single GPU with curriculum learning support"""
    
    if config is None:
        config = TrainingConfig()
    
    # Setup logging
    setup_logging(output_dir=config.output_dir)
    
    # Set seed
    set_seed(config.seed)
    
    # Load environment variables (including WANDB_API_KEY and HF_TOKEN)
    env_path = os.path.join(os.path.dirname(__file__), "key.env")
    load_env_file(env_path)

    init_wandb_if_enabled(config)

    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Load pretrained model
    model, model_config, teacher_model = load_pretrained_model(config)

    model = model.to("cuda")
    if config.use_torch_compile:
        compile_mode = config.torch_compile_mode
        compile_dynamic = config.torch_compile_dynamic
        compile_backend = config.torch_compile_backend
        compile_fullgraph = config.torch_compile_fullgraph
        
        # Configure torch._dynamo for verbose logging and debugging
        try:
            import torch._dynamo.config as dynamo_config
            # Enable capturing scalar outputs to reduce graph breaks
            dynamo_config.capture_scalar_outputs = True
            dynamo_config.capture_dynamic_output_shape_ops = True
                
        except Exception as e:
            logger.warning(f"Could not configure torch._dynamo: {e}")
        
        # Log all relevant environment variables for debugging
        logger.info("="*80)
        logger.info("🔍 Torch Compile Debug Settings:")
        logger.info("="*80)
        logger.info(f"  TORCHDYNAMO_VERBOSE={os.environ.get('TORCHDYNAMO_VERBOSE', '0')}")
        logger.info(f"  TORCH_LOGS={os.environ.get('TORCH_LOGS', 'not set')}")
        logger.info("="*80)
        logger.info("💡 To enable detailed logging, set environment variables before running:")
        logger.info("   export TORCHDYNAMO_VERBOSE=1  # Basic verbose")
        logger.info("   export TORCHDYNAMO_VERBOSE=2  # More detail")
        logger.info("   export TORCH_LOGS='+dynamo'   # Additional dynamo logs")
        logger.info("="*80)
        
        model = torch.compile(
            model,
            mode=compile_mode,
            backend=compile_backend,
            dynamic=compile_dynamic,
            fullgraph=compile_fullgraph,
        )

    if teacher_model is not None:
        teacher_model = teacher_model.to("cuda")
        teacher_model.eval()
        if config.use_torch_compile_teacher:
            teacher_model = torch.compile(
                teacher_model,
                mode=config.torch_compile_mode_teacher,
                dynamic=config.torch_compile_dynamic_teacher,
                backend=config.torch_compile_backend_teacher,
                fullgraph=config.torch_compile_fullgraph_teacher,
            )
    
    # DEBUG: verification of config values after model loading
    logger.info("="*80)
    logger.info("🔍 DEBUG: Final Model Config Verification")
    logger.info("="*80)
    logger.info(f"  model.config.encoder_layerdrop: {model.config.encoder_layerdrop}")
    logger.info(f"  model.config.decoder_layerdrop: {model.config.decoder_layerdrop}")
    logger.info(f"  model.config.speech_encoder_dropout: {model.config.speech_encoder_dropout}")
    logger.info(f"  model.config.speech_encoder_layerdrop: {model.config.speech_encoder_layerdrop}")
    logger.info("="*80)
    
    # Enable gradient checkpointing based on config
    if config.gradient_checkpointing:
        logger.info("Configuring gradient checkpointing for student model...")
        _enable_gradient_checkpointing(model, config)

    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    
    # Create datasets and dataloader
    logger.info("Creating datasets")
    train_dataset = ViBaSpeechToTextDataset(
        excel_path=config.excel_paths,
        audio_col=config.audio_col,
        vie_col=config.vie_col,
        eng_col=config.eng_col,
        target_sr=16000,
        mono=True,
        use_cache=False,
        processor=processor,
        max_audio_length=config.max_audio_length,
        max_text_length=config.max_text_length,
        use_augmentation=getattr(config, 'use_augmentation', False),
        noise_dir=getattr(config, 'noise_dir', "data_aug/musan"),
        rir_dir=getattr(config, 'rir_dir', "data_aug/rir_noises"),
        aug_noise_prob=getattr(config, 'aug_noise_prob', 0.6),
        aug_rir_prob=getattr(config, 'aug_rir_prob', 0.5),
        aug_pitch_prob=getattr(config, 'aug_pitch_prob', 0.5),
    )
    
    # DEBUG: Check if augmentation was created
    logger.info("="*80)
    logger.info("🔍 DEBUG: Data Augmentation Status")
    logger.info("="*80)
    if train_dataset.augment_pipeline is not None:
        logger.info("✓ Audio augmentation (Audiomentations) is ENABLED")
        logger.info(f"  use_augmentation: {train_dataset.use_augmentation}")
    else:
        if train_dataset.use_augmentation:
            logger.warning("✗ Audio augmentation (Audiomentations) is DISABLED")
            logger.warning("  Reason: Audiomentations not available or no valid transforms configured")
        else:
            logger.info("  Audio augmentation is disabled (use_augmentation=False)")
    logger.info("="*80)

    # Default parameters for SeamlessM4TFeatureExtractor
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )

    data_collator = DataCollatorSpeechToText(
        feature_extractor=feature_extractor,
        processor=processor,
        padding=True,
        pad_to_multiple_of=8,
        target_language="vie",
        pivot_language="eng",
        use_spec_augment=getattr(config, 'use_spec_augment', False),
        spec_augment_params={
            "freq_mask_width": getattr(config, 'spec_augment_freq_mask_width', 27),
            "n_freq_mask": getattr(config, 'spec_augment_n_freq_mask', 2),
            "time_mask_width": getattr(config, 'spec_augment_time_mask_width', 80),
            "n_time_mask": getattr(config, 'spec_augment_n_time_mask', 2),
        }
    )
    
    # DEBUG: Check if SpecAugment was created
    logger.info("="*80)
    logger.info("🔍 DEBUG: SpecAugment Status")
    logger.info("="*80)
    if data_collator.spec_augment is not None:
        logger.info("✓ SpecAugment is ENABLED")
        logger.info(f"  use_spec_augment: {data_collator.use_spec_augment}")
        logger.info("  Type: torchaudio (TimeMasking + FrequencyMasking)")
    else:
        logger.warning("✗ SpecAugment is DISABLED")
        logger.warning("  Reason: torchaudio SpecAugment failed to initialize")
    logger.info("="*80)
    
    # Create StatefulDataLoader (checkpointable iteration state)
    dataloader_generator = torch.Generator()
    dataloader_generator.manual_seed(config.seed)

    train_dataloader = StatefulDataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=os.cpu_count() or 8,
        pin_memory=True,
        prefetch_factor=os.cpu_count() or 8,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=dataloader_generator,
        persistent_workers=False,
    )
    
    # Calculate total training steps
    num_update_steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
    total_training_steps = num_update_steps_per_epoch * config.num_epochs
    
    logger.info(f"Dataset size: {len(train_dataset)} samples")
    logger.info(f"Steps per epoch: {num_update_steps_per_epoch}")
    logger.info(f"Total training steps: {total_training_steps}")
    
    # Calculate stage steps using config method
    stage_a_steps, stage_b_steps, stage_c_steps = config.calculate_stage_steps(total_training_steps)
    
    # Update config with calculated values
    if config.stage_a_steps is None:
        config.stage_a_steps = stage_a_steps
    
    logger.info("\n" + "="*70)
    logger.info("CURRICULUM LEARNING PLAN")
    logger.info("="*70)
    logger.info(f"Stage A (Encoder-only):           {stage_a_steps:,} steps")
    logger.info(f"Stage B (Top-{config.unfreeze_top_k} decoder layers): {stage_b_steps:,} steps")
    logger.info(f"  └─ Split into {config.num_stage_b_rounds} rounds")
    logger.info(f"Stage C (Full decoder):           {stage_c_steps:,} steps")
    logger.info(f"Total:                            {total_training_steps:,} steps")
    logger.info("="*70 + "\n")
    
    if not config.enable_curriculum:
        logger.warning("Curriculum learning DISABLED - Please enable in config")
        return
    
    # ========================================================================
    # STAGE A: Encoder-only training
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE A: ENCODER-ONLY TRAINING")
    logger.info("#"*70 + "\n")
    
    # Setup Stage A
    setup_stage_a(model, config)
    
    # Create optimizer and scheduler
    # IMPORTANT: Warmup should be calculated based on TOTAL training steps, not just Stage A
    warmup_steps = max(config.min_warmup_steps, int(config.warmup_ratio * total_training_steps))
    optimizer = create_optimizer(model, config, stage="A")
    scheduler = create_cosine_scheduler(optimizer, config, total_training_steps, warmup_steps)
    
    logger.info(f"✓ Created optimizer and scheduler (warmup: {warmup_steps} steps out of {total_training_steps} total steps)")
    
    # Initialize resume_metadata
    resume_metadata = None
    
    # Resume from checkpoint if specified
    if config.resume_from_checkpoint is not None:
        checkpoint_path = config.resume_from_checkpoint
        # If checkpoint_path is a directory containing checkpoints, find latest
        if os.path.isdir(checkpoint_path) and not checkpoint_path.endswith("checkpoint-"):
            checkpoint_dir = os.path.join(config.output_dir, "checkpoints") if config.checkpoint_dir is None else config.checkpoint_dir
            if checkpoint_path == checkpoint_dir or checkpoint_path == os.path.join(config.output_dir, "checkpoints"):
                latest_checkpoint = find_latest_checkpoint(checkpoint_path)
                if latest_checkpoint:
                    checkpoint_path = latest_checkpoint
                    logger.info(f"Using latest checkpoint: {latest_checkpoint}")
        
        logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        
        # Load checkpoint
        try:
            # Prefer generic loader first: it auto-detects pytorch_model.bin vs DCP.
            resume_metadata = load_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                config=config,
                dataloader=train_dataloader,
                strict=False,
            )
            logger.info(f"✓ Resumed from checkpoint: step={resume_metadata.get('step', '?')}, "
                       f"global_step={resume_metadata.get('global_step', '?')}, "
                       f"stage={resume_metadata.get('stage', '?')}")
        except Exception as e:
            # Fallback to DCP explicit path (legacy compatibility).
            logger.warning(f"load_checkpoint failed, trying DCP resume_training_state: {e}")
            try:
                resume_metadata = resume_training_state(
                    checkpoint_path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    dataloader=train_dataloader,
                    scaler=None,  # Will be set in trainer
                )
                logger.info(f"✓ Resumed from DCP checkpoint: step={resume_metadata.get('step', '?')}, "
                           f"global_step={resume_metadata.get('global_step', '?')}, "
                           f"stage={resume_metadata.get('stage', '?')}")
            except Exception as e2:
                logger.error(f"Failed to resume from checkpoint: {e2}")
                raise
    
    # Create trainer
    trainer = CurriculumTrainer(
        model=model,
        teacher_model=teacher_model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        rank=0,
        processor=processor,
        feature_extractor=feature_extractor,
        stage_steps={"A": stage_a_steps, "B": stage_b_steps, "C": stage_c_steps},
    )
    
    # Restore trainer state from checkpoint if resumed
    if resume_metadata is not None:
        trainer.global_step = resume_metadata.get('global_step', 0)
        logger.info(f"Restored trainer global_step to {trainer.global_step}")
        
        # Restore scaler state if available
        if trainer.scaler is not None and 'scaler' in resume_metadata:
            try:
                trainer.scaler.load_state_dict(resume_metadata['scaler'])
                logger.info("✓ Restored scaler state")
            except Exception as e:
                logger.warning(f"Failed to restore scaler state: {e}")
    
    # Determine which stage to start/resume from
    if resume_metadata is not None:
        stage_from_checkpoint = resume_metadata.get('stage')
        resume_stage = stage_from_checkpoint if stage_from_checkpoint is not None else 'B'
        
        global_step_from_checkpoint = resume_metadata.get('global_step')
        resume_global_step = global_step_from_checkpoint if global_step_from_checkpoint is not None else 0
        
        logger.info(f"\n{'='*70}")
        logger.info(f"RESUMING TRAINING")
        logger.info(f"{'='*70}")
        logger.info(f"Resume stage: {resume_stage} (from checkpoint: {stage_from_checkpoint if stage_from_checkpoint is not None else 'not found, using default'})")
        logger.info(f"Resume global_step: {resume_global_step} (from checkpoint: {global_step_from_checkpoint if global_step_from_checkpoint is not None else 'not found, using default'})")
        logger.info(f"{'='*70}\n")
        
        # Calculate remaining steps for each stage
        remaining_stage_a = max(0, stage_a_steps - resume_global_step) if resume_stage == 'A' or resume_stage.startswith('A') else 0
        remaining_stage_b = max(0, stage_b_steps - (resume_global_step - stage_a_steps)) if resume_stage == 'B' or resume_stage.startswith('B') else 0
        remaining_stage_c = max(0, stage_c_steps - (resume_global_step - stage_a_steps - stage_b_steps)) if resume_stage == 'C' or resume_stage.startswith('C') else 0
        
        # Continue training from appropriate stage
        if remaining_stage_a > 0:
            logger.info(f"Continuing Stage A from step {resume_global_step} ({remaining_stage_a} steps remaining)")
            trainer.train_stage(stage="A", num_steps=remaining_stage_a)
            global_step = trainer.global_step
        elif remaining_stage_b > 0:
            logger.info(f"Continuing Stage B from step {resume_global_step} ({remaining_stage_b} steps remaining)")
            trainer.train_stage(stage=resume_stage if resume_stage.startswith('B') else "B_R0", num_steps=remaining_stage_b)
            global_step = trainer.global_step
        elif remaining_stage_c > 0:
            logger.info(f"Continuing Stage C from step {resume_global_step} ({remaining_stage_c} steps remaining)")
            trainer.train_stage(stage="C", num_steps=remaining_stage_c)
            global_step = trainer.global_step
        else:
            logger.info("Training already completed, nothing to resume")
            global_step = trainer.global_step
    else:
        # Train Stage A (normal start)
        trainer.train_stage(stage="A", num_steps=stage_a_steps)
        global_step = trainer.global_step
    
    
    # ========================================================================
    # STAGE B: Unfreeze top-k decoder layers (Progressive rounds)
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE B: PROGRESSIVE UNFREEZE TOP-K DECODER LAYERS")
    logger.info("#"*70 + "\n")
    
    num_stage_b_rounds = config.num_stage_b_rounds if config.num_stage_b_rounds is not None else 1
    stage_b_steps_per_round = stage_b_steps // num_stage_b_rounds
    
    for round_idx in range(num_stage_b_rounds):
        logger.info(f"\n{'─'*70}")
        logger.info(f"Stage B - Round {round_idx + 1}/{num_stage_b_rounds}")
        logger.info(f"{'─'*70}")
        
        # Unfreeze layers progressively
        setup_stage_b(model, config, round_idx=None if config.num_stage_b_rounds is None else round_idx)
        
        # Add newly unfrozen parameters to optimizer
        current_multiplier = get_current_lr_multiplier(
            global_step, total_training_steps, warmup_steps, config.min_lr_ratio
        )
        num_added = add_new_param_groups_to_optimizer(
            optimizer, model, config, stage="B",
            current_lr_multiplier=current_multiplier,
            round_idx=round_idx
        )
        if num_added > 0:
            logger.info(f"Round {round_idx}: Added {num_added} new parameters to optimizer")
        
        # Train this round
        steps_this_round = stage_b_steps_per_round
        if round_idx == num_stage_b_rounds - 1:
            # Last round: train remaining steps
            steps_this_round = stage_b_steps - (stage_b_steps_per_round * (num_stage_b_rounds - 1))
        
        trainer.train_stage(stage=f"B_R{round_idx}", num_steps=steps_this_round)
        global_step = trainer.global_step
    
    logger.info(f"\n✓ Completed all {num_stage_b_rounds} rounds of Stage B")
    
    # ========================================================================
    # STAGE C: Full decoder unfrozen
    # ========================================================================
    if stage_c_steps > 1:
        logger.info("\n" + "#"*70)
        logger.info("# STAGE C: FULL DECODER TRAINING")
        logger.info("#"*70 + "\n")
        
        # Setup Stage C - unfreeze all remaining decoder layers
        setup_stage_c(model, config)
        
        # Add newly unfrozen parameters to existing optimizer
        current_multiplier = get_current_lr_multiplier(
            global_step, total_training_steps, warmup_steps, config.min_lr_ratio
        )
        num_added = add_new_param_groups_to_optimizer(
            optimizer, model, config, stage="C",
            current_lr_multiplier=current_multiplier
        )
        logger.info(f"Stage C: Added {num_added} new parameters to optimizer")
        
        # Train Stage C
        trainer.train_stage(stage="C", num_steps=stage_c_steps)
        global_step = trainer.global_step
    
    # Cleanup
    finish_wandb_if_enabled(config)
    
    logger.info("Training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SeamlessM4T v2 on single GPU with curriculum learning")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}
        config = TrainingConfig(**cfg_dict)
        main(config)
    else:
        main()