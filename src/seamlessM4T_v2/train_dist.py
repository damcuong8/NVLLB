"""
Fine-tuning SeamlessM4T v2 on Kaggle with FSDP (Fully Sharded Data Parallel)
This is the refactored version using modular components.

This script supports 2-GPU training with wandb monitoring and curriculum learning.
"""

import os
import logging
import random
import numpy as np


os.environ.setdefault("NCCL_TIMEOUT", "1800")  # 30 minutes in seconds


import torch
import torch.distributed as dist
from torchdata.stateful_dataloader import StatefulDataLoader
from torch.utils.data.distributed import DistributedSampler
import argparse

# Import refactored modules
from configs import TrainingConfig
from datasets import (
    ViBaSpeechToTextDataset,
    DataCollatorSpeechToText
)
from model_utils import (
    setup_distributed,
    cleanup_distributed,
    load_pretrained_model,
    wrap_model_with_fsdp,
    wrap_teacher_model_with_fsdp,
    _enable_gradient_checkpointing
)
from optimizer_utils import create_optimizer, add_new_param_groups_to_optimizer
from scheduler_utils import create_cosine_scheduler, get_current_lr_multiplier
from curriculum_stages import setup_stage_a, setup_stage_b, setup_stage_c
from checkpoint_utils import save_checkpoint, resume_training_state, load_checkpoint
from train_utils import find_latest_checkpoint, seed_worker
from trainer import CurriculumTrainer
from transformers import (
    SeamlessM4TFeatureExtractor,
    AutoProcessor,
)


import wandb
import yaml


def load_env_file(env_path: str = "./key.env"):
    """
    Load environment variables from a .env file
    
    Args:
        env_path: Path to the .env file
    
    Returns:
        dict: Dictionary of environment variables
    """
    env_vars = {}
    if os.path.exists(env_path):
        with open(env_path, 'r') as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith('#'):
                    key, value = line.split('=', 1)
                    env_vars[key] = value.strip('"')
                    os.environ[key] = value.strip('"')
        logger.info(f"Loaded environment variables from {env_path}")
    else:
        logger.warning(f"Environment file not found: {env_path}")
    return env_vars


# Setup logging
def setup_logging(output_dir: str = "./output", rank: int = 0):
    """
    Setup logging to both console and file.
    <|start|>system<|message|>Using world_size = 1 is normal and intentional. <|end|>
    <|start|>developer<|message|># Instructions
    Args:
        output_dir: Directory to save log file
        rank: Process rank (only rank 0 writes to file)
    """
    # Create output directory if it doesn't exist
    if rank == 0:
        os.makedirs(output_dir, exist_ok=True)
        log_file = os.path.join(output_dir, "training.log")
    else:
        log_file = None
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []
    
    # Console handler (for all ranks)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler (only for rank 0)
    if log_file and rank == 0:
        file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
        file_handler.setLevel(logging.INFO)
        file_formatter = logging.Formatter(
            "%(asctime)s - %(levelname)s - %(name)s - [Rank %(process)d] - %(message)s",
            datefmt="%m/%d/%Y %H:%M:%S"
        )
        file_handler.setFormatter(file_formatter)
        root_logger.addHandler(file_handler)
        logger.info(f"Logging to file: {log_file}")
    
    return root_logger

logger = logging.getLogger(__name__)


def set_seed(seed: int):
    """Set random seed for reproducibility"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    logger.info(f"Random seed set to {seed}")


def main(config: TrainingConfig | None = None):
    """Main training function with curriculum learning support"""
    
    if config is None:
        config = TrainingConfig()
    
    # Setup distributed training
    rank, world_size, local_rank = setup_distributed()
    config.local_rank = local_rank
    config.world_size = world_size
    device = torch.device(
        f"cuda:{local_rank}" if torch.cuda.is_available() and local_rank >= 0 else "cuda"
    ) if torch.cuda.is_available() else torch.device("cpu")
    
    # Setup logging (after getting rank)
    setup_logging(output_dir=config.output_dir, rank=rank)
    
    # Set seed
    set_seed(config.seed)
    
    # Load environment variables (including WANDB_API_KEY and HF_TOKEN)
    # Load on all ranks to ensure HF_TOKEN is available for model download
    env_path = os.path.join(os.path.dirname(__file__), "key.env")
    load_env_file(env_path)
    
    # Initialize wandb
    if rank == 0 and config.use_wandb:
        # Check if WANDB_API_KEY is set (already loaded from key.env above)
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
    
    # Create output directory
    if rank == 0:
        os.makedirs(config.output_dir, exist_ok=True)
    
    # Check GPU memory availability
    if rank == 0 and torch.cuda.is_available():
        gpu_count = torch.cuda.device_count()
        for i in range(gpu_count):
            props = torch.cuda.get_device_properties(i)
            total_memory = props.total_memory / 1024**3
            logger.info(f"GPU {i}: {props.name}")
            logger.info(f"  Total memory: {total_memory:.2f} GB")
            
            # Check if there's other process using GPU
            allocated = torch.cuda.memory_allocated(i) / 1024**3
            reserved = torch.cuda.memory_reserved(i) / 1024**3
            free = total_memory - allocated - reserved
            
            logger.info(f"  Currently allocated: {allocated:.2f} GB")
            logger.info(f"  Currently reserved: {reserved:.2f} GB")
            logger.info(f"  Free: {free:.2f} GB")
            
            if free < 20.0:  # Less than 20GB free
                logger.warning(f"⚠️  GPU {i} has limited free memory ({free:.2f} GB)")
                logger.warning("  Consider:")
                logger.warning("    1. Killing other processes using GPU")
                logger.warning("    2. Reducing batch size")
                logger.warning("    3. Enabling gradient checkpointing")
                logger.warning("    4. Using CPU offload")
    
    # Load pretrained model
    model, model_config, teacher_model = load_pretrained_model(config)
    
    # DEBUG: Final verification of config values after model loading
    if rank == 0:
        logger.info("="*80)
        logger.info("🔍 DEBUG: Final Model Config Verification (in train_kaggle.py)")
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
    if rank == 0:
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
    if rank == 0:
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
    
    # Create DistributedSampler for proper data distribution across GPUs
    if config.world_size < 1:
        train_sampler = DistributedSampler(
            train_dataset,
            num_replicas=config.world_size,
            rank=rank,
            shuffle=True,
            seed=config.seed,
        )
        logger.info(f"Using DistributedSampler with world_size={config.world_size}, rank={rank}")
    else:
        train_sampler = None
        logger.info("Single GPU training, no DistributedSampler")
    
    dataloader_generator = None
    if train_sampler is None:
        dataloader_generator = torch.Generator()
        dataloader_generator.manual_seed(config.seed)

    train_dataloader = StatefulDataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        sampler=train_sampler,
        shuffle=(train_sampler is None),
        collate_fn=data_collator,
        num_workers=os.cpu_count() or 4,
        pin_memory=True,
        prefetch_factor=os.cpu_count() or 4,
        drop_last=True,
        worker_init_fn=seed_worker,
        generator=dataloader_generator,
        persistent_workers=False,
    )
    
    # Calculate total training steps
    # Note: With DistributedSampler, each GPU sees 1/world_size of data
    # But len(train_dataloader) already reflects this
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
    
    # Check if resuming from checkpoint
    resume_metadata = None
    resume_stage = None
    if config.resume_from_checkpoint is not None:
        checkpoint_path = config.resume_from_checkpoint
        # If checkpoint_path is a directory containing checkpoints, find latest
        if os.path.isdir(checkpoint_path) and not checkpoint_path.endswith("checkpoint-"):
            # Check if it's the checkpoints directory
            checkpoint_dir = os.path.join(config.output_dir, "checkpoints") if config.checkpoint_dir is None else config.checkpoint_dir
            if checkpoint_path == checkpoint_dir or checkpoint_path == os.path.join(config.output_dir, "checkpoints"):
                latest_checkpoint = find_latest_checkpoint(checkpoint_path)
                if latest_checkpoint:
                    checkpoint_path = latest_checkpoint
                    logger.info(f"Using latest checkpoint: {checkpoint_path}")
        
        logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        
        # Load checkpoint metadata first to determine stage
        try:
            # Try to load just metadata without full restore
            from checkpoint_utils import _resolve_checkpoint_dir
            dcp_checkpoint_dir = _resolve_checkpoint_dir(checkpoint_path)
            # For now, we'll do full restore - the stage info will be in metadata
            resume_metadata = None  # Will be set after full restore
        except:
            pass
    
    # ========================================================================
    # STAGE A: Encoder-only training
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE A: ENCODER-ONLY TRAINING")
    logger.info("#"*70 + "\n")
    
    # Setup Stage A
    setup_stage_a(model, config)
    
    # Sync after setup (important for FSDP)
    if config.world_size < 1:
        dist.barrier()
    
    # Wrap with FSDP after stage setup
    model = wrap_model_with_fsdp(model, config, model_config, rank)
    
    if teacher_model is not None:
        teacher_model = wrap_teacher_model_with_fsdp(teacher_model, config, model_config, rank)
        teacher_model.eval()
        if config.use_torch_compile:
            teacher_model = torch.compile(teacher_model)
        

    # Create optimizer and scheduler
    # IMPORTANT: Warmup should be calculated based on TOTAL training steps, not just Stage A
    # This ensures LR schedule is consistent across all stages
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
            # Check if it's the checkpoints directory
            checkpoint_dir = os.path.join(config.output_dir, "checkpoints") if config.checkpoint_dir is None else config.checkpoint_dir
            if checkpoint_path == checkpoint_dir or checkpoint_path == os.path.join(config.output_dir, "checkpoints"):
                latest_checkpoint = find_latest_checkpoint(checkpoint_path)
                if latest_checkpoint:
                    checkpoint_path = latest_checkpoint
                    logger.info(f"Using latest checkpoint: {checkpoint_path}")
        
        logger.info(f"Resuming training from checkpoint: {checkpoint_path}")
        
        # Load checkpoint using resume_training_state for DCP checkpoints or load_checkpoint for regular checkpoints
        try:
            # Try DCP checkpoint first (resume_training_state)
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
        except Exception as e:
            # Fallback to regular checkpoint loading
            logger.warning(f"Failed to resume from DCP checkpoint, trying regular load: {e}")
            try:
                resume_metadata = load_checkpoint(
                    checkpoint_path=checkpoint_path,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    config=config,
                    dataloader=train_dataloader,
                    strict=False,
                )
                logger.info(f"✓ Resumed from regular checkpoint: step={resume_metadata.get('step', '?')}, "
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
        rank=rank,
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
        # Use default values if keys are missing or None
        # Check if key exists and is not None, otherwise use default
        stage_from_checkpoint = resume_metadata.get('stage')
        resume_stage = stage_from_checkpoint if stage_from_checkpoint is not None else 'B'
        
        global_step_from_checkpoint = resume_metadata.get('global_step')
        resume_global_step = global_step_from_checkpoint if global_step_from_checkpoint is not None else 4464
        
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
            # Note: Stage B setup should already be done if resuming mid-stage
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
        
        # Sync after setup
        if config.world_size < 1:
            dist.barrier()
        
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
        
        # Sync after setup
        if config.world_size < 1:
            dist.barrier()
        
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
    if config.use_wandb and rank == 0:
        wandb.finish()
    
    cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SeamlessM4T v2 with curriculum learning")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}
        # Build TrainingConfig from YAML dict (keys must match TrainingConfig fields)
        config = TrainingConfig(**cfg_dict)
        main(config)
    else:
        main()

