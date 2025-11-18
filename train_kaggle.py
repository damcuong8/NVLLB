"""
Fine-tuning SeamlessM4T v2 on Kaggle with FSDP (Fully Sharded Data Parallel)
This is the refactored version using modular components.

This script supports 2-GPU training with wandb monitoring and curriculum learning.
"""

import os
import logging
import random
import numpy as np

# Set NCCL timeout BEFORE importing torch.distributed
# Increase timeout to 30 minutes for large checkpoint uploads
os.environ.setdefault("NCCL_TIMEOUT", "1800")  # 30 minutes in seconds

# Enable hf_transfer for faster uploads (5-10x faster)
# Install: pip install hf_transfer
os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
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
    create_model,
    wrap_model_with_fsdp
)
from optimizer_utils import create_optimizer, add_new_param_groups_to_optimizer
from scheduler_utils import create_cosine_scheduler, get_current_lr_multiplier
from training_stages import setup_stage_a, setup_stage_b, setup_stage_c
from checkpoint_utils import save_checkpoint
from trainer import CurriculumTrainer
from transformers import (
    SeamlessM4TFeatureExtractor,
    AutoProcessor,
)

# Check wandb availability
try:
    import wandb
    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False
    print("Warning: wandb not installed. Install with: pip install wandb")

# Optional YAML support for external config files
try:
    import yaml
    YAML_AVAILABLE = True
except ImportError:
    YAML_AVAILABLE = False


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
    
    # Setup logging (after getting rank)
    setup_logging(output_dir=config.output_dir, rank=rank)
    
    # Set seed
    set_seed(config.seed)
    
    # Load environment variables (including WANDB_API_KEY and HF_TOKEN)
    # Load on all ranks to ensure HF_TOKEN is available for model download
    env_path = os.path.join(os.path.dirname(__file__), "key.env")
    load_env_file(env_path)
    
    # Initialize wandb
    if rank == 0 and config.use_wandb and WANDB_AVAILABLE:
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
    
    # Create model
    model, model_config = create_model(config)
    
    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large") 
    
    # Create datasets and dataloader
    logger.info("Creating datasets")
    train_dataset = ViBaSpeechToTextDataset(
        excel_path=config.excel_path,
        audio_col=config.audio_col,
        vi_col=config.vi_col,
        en_col=config.en_col,
        target_sr=16000,
        mono=True,
        augment_fn=None,
        use_cache=False,
        processor=processor,
        max_audio_length=config.max_audio_length,
        max_text_length=config.max_text_length,
    )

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
        target_language="vi",
        pivot_language="en"
    )
    
    # Create DistributedSampler for proper data distribution across GPUs
    if config.world_size > 1:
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
    
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        sampler=train_sampler,  # Use sampler instead of shuffle
        shuffle=(train_sampler is None),  # Only shuffle if no sampler
        collate_fn=data_collator,
        num_workers=2,
        pin_memory=True,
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
    
    # ========================================================================
    # STAGE A: Encoder-only training
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE A: ENCODER-ONLY TRAINING")
    logger.info("#"*70 + "\n")
    
    # Setup Stage A
    setup_stage_a(model, config)
    
    # Sync after setup (important for FSDP)
    if config.world_size > 1:
        dist.barrier()
    
    # Wrap with FSDP after stage setup
    model = wrap_model_with_fsdp(model, config, model_config, rank)
    
    # Create optimizer and scheduler
    # IMPORTANT: Warmup should be calculated based on TOTAL training steps, not just Stage A
    # This ensures LR schedule is consistent across all stages
    warmup_steps = max(config.min_warmup_steps, int(config.warmup_ratio * total_training_steps))
    optimizer = create_optimizer(model, config, stage="A")
    scheduler = create_cosine_scheduler(optimizer, config, total_training_steps, warmup_steps)
    
    logger.info(f"✓ Created optimizer and scheduler (warmup: {warmup_steps} steps out of {total_training_steps} total steps)")
    
    # Create trainer
    trainer = CurriculumTrainer(
        model=model,
        train_dataloader=train_dataloader,
        optimizer=optimizer,
        scheduler=scheduler,
        config=config,
        rank=rank,
        processor=processor,
        feature_extractor=feature_extractor,
    )
    
    # Train Stage A
    trainer.train_stage(stage="A", num_steps=stage_a_steps)
    global_step = trainer.global_step
    
    # Evaluate after Stage A
    if rank == 0 and config.eval_after_stage:
        logger.info("\nEvaluating after Stage A...")
        trainer.run_evaluation(
            eval_dataset_path=config.eval_dataset_path,
            beam_size=config.eval_beam_size,
            max_samples=config.eval_max_samples_periodic,
            stage="A",
        )
    
    # Save Stage A checkpoint
    if rank == 0:
        save_checkpoint(model, optimizer, scheduler, 0, global_step, config, rank, stage="A")
    
    # ========================================================================
    # STAGE B: Unfreeze top-k decoder layers (Progressive rounds)
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE B: PROGRESSIVE UNFREEZE TOP-K DECODER LAYERS")
    logger.info("#"*70 + "\n")
    
    stage_b_steps_per_round = stage_b_steps // config.num_stage_b_rounds
    
    for round_idx in range(config.num_stage_b_rounds):
        logger.info(f"\n{'─'*70}")
        logger.info(f"Stage B - Round {round_idx + 1}/{config.num_stage_b_rounds}")
        logger.info(f"{'─'*70}")
        
        # Unfreeze layers progressively
        setup_stage_b(model, config, round_idx=round_idx, total_rounds=config.num_stage_b_rounds)
        
        # Sync after setup
        if config.world_size > 1:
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
        if round_idx == config.num_stage_b_rounds - 1:
            # Last round: train remaining steps
            steps_this_round = stage_b_steps - (stage_b_steps_per_round * (config.num_stage_b_rounds - 1))
        
        trainer.train_stage(stage=f"B_R{round_idx}", num_steps=steps_this_round)
        global_step = trainer.global_step
        
        # Save checkpoint after each round (every 2 rounds)
        if rank == 0 and (round_idx + 1) % 2 == 0:
            save_checkpoint(model, optimizer, scheduler, 0, global_step, config, rank, stage=f"B-round{round_idx+1}")
    
    # Save Stage B final checkpoint
    if rank == 0:
        save_checkpoint(model, optimizer, scheduler, 0, global_step, config, rank, stage="B")
    
    logger.info(f"\n✓ Completed all {config.num_stage_b_rounds} rounds of Stage B")
    
    # Evaluate after Stage B
    if rank == 0 and config.eval_after_stage:
        logger.info("\nEvaluating after Stage B...")
        trainer.run_evaluation(
            eval_dataset_path=config.eval_dataset_path,
            beam_size=config.eval_beam_size,
            max_samples=config.eval_max_samples_periodic,
            stage="B",
        )
    
    # ========================================================================
    # STAGE C: Full decoder unfrozen
    # ========================================================================
    logger.info("\n" + "#"*70)
    logger.info("# STAGE C: FULL DECODER TRAINING")
    logger.info("#"*70 + "\n")
    
    # Setup Stage C - unfreeze all remaining decoder layers
    setup_stage_c(model, config)
    
    # Sync after setup
    if config.world_size > 1:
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
    
    # Save final checkpoint
    if rank == 0:
        save_checkpoint(model, optimizer, scheduler, 0, global_step, config, rank, stage="C")
    
    # Final evaluation after Stage C
    if rank == 0:
        logger.info("\n🔍 Running FINAL evaluation...")
        trainer.run_evaluation(
            eval_dataset_path=config.eval_dataset_path,
            beam_size=config.eval_beam_size,
            max_samples=config.eval_max_samples_final,  # Evaluate all samples for final
            stage="C_final",
        )
        logger.info(f"\n{'='*70}")
        logger.info(f"🎉 Training completed! Final checkpoint saved at step {global_step}")
        logger.info(f"{'='*70}\n")
    
    # Cleanup
    if config.use_wandb and WANDB_AVAILABLE and rank == 0:
        wandb.finish()
    
    cleanup_distributed()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SeamlessM4T v2 with curriculum learning")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args = parser.parse_args()

    if args.config is not None:
        if not YAML_AVAILABLE:
            raise ImportError("pyyaml is required to load YAML configs. Install with: pip install pyyaml")
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}
        # Build TrainingConfig from YAML dict (keys must match TrainingConfig fields)
        config = TrainingConfig(**cfg_dict)
        main(config)
    else:
        main()

