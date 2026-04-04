"""
LoRA training script for SeamlessM4T v2 using PEFT
Simplified training without curriculum learning
"""

import os
import logging
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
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
from optimizer_utils import create_optimizer
from scheduler_utils import create_cosine_scheduler
from checkpoint_utils import save_checkpoint, load_checkpoint
from train_utils import find_latest_checkpoint
from trainer import CurriculumTrainer
from transformers import (
    SeamlessM4TFeatureExtractor,
    AutoProcessor,
)

# PEFT imports
from peft import (
    LoraConfig,
    get_peft_model,
    TaskType,
    PeftModel,
    prepare_model_for_kbit_training,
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
def setup_logging(output_dir: str = "./output"):
    """
    Setup logging to both console and file.
    
    Args:
        output_dir: Directory to save log file
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)
    log_file = os.path.join(output_dir, "training_lora.log")
    
    # Configure root logger
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)
    
    # Remove existing handlers to avoid duplicates
    root_logger.handlers = []
    
    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
        datefmt="%m/%d/%Y %H:%M:%S"
    )
    console_handler.setFormatter(console_formatter)
    root_logger.addHandler(console_handler)
    
    # File handler
    file_handler = logging.FileHandler(log_file, mode='a', encoding='utf-8')
    file_handler.setLevel(logging.INFO)
    file_formatter = logging.Formatter(
        "%(asctime)s - %(levelname)s - %(name)s - %(message)s",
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


def setup_lora_model(model, config: TrainingConfig):
    """
    Setup LoRA adapters for the model using PEFT
    
    Args:
        model: The base model
        config: TrainingConfig with LoRA parameters
        
    Returns:
        Model with LoRA adapters applied
    """
    logger.info("="*80)
    logger.info("🔧 SETTING UP LoRA ADAPTERS")
    logger.info("="*80)
    
    # Check if model already has PEFT adapters
    if isinstance(model, PeftModel):
        logger.warning("Model already has PEFT adapters. Skipping LoRA setup.")
        return model
    
    # Determine task type
    task_type_map = {
        "FEATURE_EXTRACTION": TaskType.FEATURE_EXTRACTION,
        "CAUSAL_LM": TaskType.CAUSAL_LM,
        "SEQ_2_SEQ_LM": TaskType.SEQ_2_SEQ_LM,
    }
    task_type = task_type_map.get(config.lora_task_type, TaskType.SEQ_2_SEQ_LM)
    
    # Create LoRA config
    lora_config = LoraConfig(
        r=config.lora_r,
        lora_alpha=config.lora_alpha,
        target_modules=config.lora_target_modules,
        lora_dropout=config.lora_dropout,
        bias=config.lora_bias,
        task_type=task_type,
    )
    
    logger.info(f"LoRA Configuration:")
    logger.info(f"  - Rank (r): {config.lora_r}")
    logger.info(f"  - Alpha: {config.lora_alpha}")
    logger.info(f"  - Dropout: {config.lora_dropout}")
    logger.info(f"  - Bias: {config.lora_bias}")
    logger.info(f"  - Task Type: {config.lora_task_type}")
    logger.info(f"  - Target Modules: {config.lora_target_modules}")
    
    # Apply LoRA to model
    model = get_peft_model(model, lora_config)
    
    # Print trainable parameters
    model.print_trainable_parameters()
    
    logger.info("="*80)
    logger.info("✅ LoRA adapters successfully applied!")
    logger.info("="*80)
    
    return model


def main(config: TrainingConfig | None = None):
    """Main training function for LoRA fine-tuning"""
    
    if config is None:
        config = TrainingConfig()
    
    # Verify LoRA is enabled
    if not config.use_lora:
        logger.warning("use_lora is False. Please set use_lora=True in config to use LoRA training.")
        logger.info("Falling back to full fine-tuning...")
        # You could return here or continue with full fine-tuning
    
    # Setup logging
    setup_logging(output_dir=config.output_dir)
    
    # Set seed
    set_seed(config.seed)
    
    # Load environment variables (including WANDB_API_KEY and HF_TOKEN)
    env_path = os.path.join(os.path.dirname(__file__), "key.env")
    load_env_file(env_path)
    
    # Initialize wandb
    if config.use_wandb:
        wandb_api_key = os.getenv("WANDB_API_KEY")
        if wandb_api_key:
            logger.info("WANDB_API_KEY found in environment - wandb will authenticate automatically")
        else:
            logger.warning("WANDB_API_KEY not found in environment variables")
        
        wandb.init(
            project=config.wandb_project,
            name=config.wandb_run_name or f"lora-r{config.lora_r}-alpha{config.lora_alpha}",
            config=vars(config),
        )
        logger.info(f"Initialized wandb project: {config.wandb_project}")
    
    # Create output directory
    os.makedirs(config.output_dir, exist_ok=True)
    
    # Load pretrained model
    logger.info("Loading base model...")
    model, model_config, teacher_model = load_pretrained_model(config)
    
    # Apply LoRA adapters
    if config.use_lora:
        model = setup_lora_model(model, config)
    
    model = model.to("cuda")
    
    if config.use_torch_compile:
        compile_mode = config.torch_compile_mode
        compile_dynamic = config.torch_compile_dynamic
        compile_backend = config.torch_compile_backend
        compile_fullgraph = config.torch_compile_fullgraph
        
        # Configure torch._dynamo for verbose logging and debugging
        try:
            import torch._dynamo.config as dynamo_config
            dynamo_config.capture_scalar_outputs = True
            dynamo_config.capture_dynamic_output_shape_ops = True
            
            verbose_env = os.environ.get("TORCHDYNAMO_VERBOSE", "0")
            if verbose_env != "0":
                try:
                    verbose_level = int(verbose_env)
                    logger.info(f"TORCHDYNAMO_VERBOSE={verbose_level} - Enabling verbose dynamo logging")
                except ValueError:
                    logger.warning(f"Invalid TORCHDYNAMO_VERBOSE value: {verbose_env}")
            
            torch_logs = os.environ.get("TORCH_LOGS")
            if torch_logs:
                logger.info(f"TORCH_LOGS={torch_logs}")
                
        except Exception as e:
            logger.warning(f"Could not configure torch._dynamo: {e}")
        
        logger.info("="*80)
        logger.info("🔍 Torch Compile Debug Settings:")
        logger.info("="*80)
        logger.info(f"  TORCHDYNAMO_VERBOSE={os.environ.get('TORCHDYNAMO_VERBOSE', '0')}")
        logger.info(f"  TORCH_LOGS={os.environ.get('TORCH_LOGS', 'not set')}")
        logger.info("="*80)
        
        model = torch.compile(
            model,
            mode=compile_mode,
            backend=compile_backend,
            dynamic=compile_dynamic,
            fullgraph=compile_fullgraph,
        )
        logger.info("Model compiled with torch.compile")

    if teacher_model is not None:
        teacher_model = teacher_model.to("cuda")
        teacher_model.eval()
        if config.use_torch_compile:
            teacher_model = torch.compile(
                teacher_model,
                mode=compile_mode,
                dynamic=compile_dynamic,
                backend=compile_backend,
                fullgraph=compile_fullgraph,
            )
    
    # Enable gradient checkpointing based on config
    if config.gradient_checkpointing:
        logger.info("Configuring gradient checkpointing for model...")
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
        use_augmentation=getattr(config, 'use_augmentation', True),
        noise_dir=getattr(config, 'noise_dir', "data_aug/musan"),
        rir_dir=getattr(config, 'rir_dir', "data_aug/rir_noises"),
        aug_noise_prob=getattr(config, 'aug_noise_prob', 0.6),
        aug_rir_prob=getattr(config, 'aug_rir_prob', 0.5),
        aug_pitch_prob=getattr(config, 'aug_pitch_prob', 0.5),
    )
    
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
        use_spec_augment=True,
    )
    
    # Create DataLoader
    train_dataloader = DataLoader(
        train_dataset,
        batch_size=config.per_device_train_batch_size,
        shuffle=True,
        collate_fn=data_collator,
        num_workers=os.cpu_count() or 4,
        pin_memory=True,
        prefetch_factor=os.cpu_count() or 4,
        drop_last=True,
    )
    
    # Calculate total training steps
    num_update_steps_per_epoch = len(train_dataloader) // config.gradient_accumulation_steps
    total_training_steps = num_update_steps_per_epoch * config.num_epochs
    
    logger.info(f"Dataset size: {len(train_dataset)} samples")
    logger.info(f"Steps per epoch: {num_update_steps_per_epoch}")
    logger.info(f"Total training steps: {total_training_steps}")
    
    # Calculate warmup steps
    warmup_steps = max(config.min_warmup_steps, int(config.warmup_ratio * total_training_steps))
    
    # Create optimizer and scheduler
    # For LoRA, we typically use a higher learning rate since we're only training adapters
    # Adjust learning rate if needed (LoRA can handle higher LR)
    optimizer = create_optimizer(model, config, stage="A")  # Use stage A config for LoRA
    scheduler = create_cosine_scheduler(optimizer, config, total_training_steps, warmup_steps)
    
    logger.info(f"✓ Created optimizer and scheduler (warmup: {warmup_steps} steps out of {total_training_steps} total steps)")
    
    # Resume from checkpoint if specified
    resume_metadata = None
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
            logger.info(f"✓ Resumed from checkpoint: step={resume_metadata.get('step', '?')}, "
                       f"global_step={resume_metadata.get('global_step', '?')}")
        except Exception as e:
            logger.error(f"Failed to resume from checkpoint: {e}")
            raise
    
    # Create trainer (using CurriculumTrainer but with single stage for LoRA)
    # We'll train all steps in a single stage since LoRA doesn't need curriculum learning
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
        stage_steps={"A": total_training_steps, "B": 0, "C": 0},  # All steps in stage A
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
    
    # Train single stage (all steps)
    logger.info("\n" + "#"*70)
    logger.info("# LoRA TRAINING")
    logger.info("#"*70 + "\n")
    
    remaining_steps = total_training_steps - trainer.global_step
    if remaining_steps > 0:
        logger.info(f"Training for {remaining_steps} steps (starting from step {trainer.global_step})")
        trainer.train_stage(stage="A", num_steps=remaining_steps)
    else:
        logger.info("Training already completed, nothing to train")
    
    # Save final LoRA adapters
    if config.use_lora:
        lora_output_dir = os.path.join(config.output_dir, "lora_adapter")
        os.makedirs(lora_output_dir, exist_ok=True)
        model.save_pretrained(lora_output_dir)
        logger.info(f"✓ Saved LoRA adapters to {lora_output_dir}")
    
    # Cleanup
    if config.use_wandb:
        wandb.finish()
    
    logger.info("LoRA training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SeamlessM4T v2 with LoRA using PEFT")
    parser.add_argument("--config", type=str, default=None, help="Path to YAML config file")
    args = parser.parse_args()

    if args.config is not None:
        with open(args.config, "r", encoding="utf-8") as f:
            cfg_dict = yaml.safe_load(f) or {}
        # Build TrainingConfig from YAML dict (keys must match TrainingConfig fields)
        config = TrainingConfig(**cfg_dict)
        # Ensure LoRA is enabled
        config.use_lora = True
        main(config)
    else:
        # Create default config with LoRA enabled
        config = TrainingConfig()
        config.use_lora = True
        main(config)

