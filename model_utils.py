"""
Model utilities for SeamlessM4T v2 training
Handles model creation, FSDP wrapping, and distributed setup
"""

import os
import logging
from functools import partial

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    BackwardPrefetch,
    CPUOffload,
)

from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText, SeamlessM4Tv2ForTextToText
from seamless_m4t_v2_config import SeamlessM4Tv2Config
from configs import TrainingConfig, FSDPStudentConfig, FSDPTeacherConfig
from memory_tracker import log_memory_stats, print_memory_summary
from accelerate import init_empty_weights


logger = logging.getLogger(__name__)


def setup_distributed():
    """
    Initialize distributed training.
    
    Returns:
        Tuple of (rank, world_size, local_rank)
    """
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world_size = int(os.environ["WORLD_SIZE"])
        local_rank = int(os.environ["LOCAL_RANK"])
    else:
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        torch.cuda.set_device(local_rank)
        dist.init_process_group(backend="nccl")
    
    logger.info(f"Distributed setup: rank={rank}, world_size={world_size}, local_rank={local_rank}")
    
    return rank, world_size, local_rank


def cleanup_distributed():
    """Cleanup distributed training"""
    if dist.is_initialized():
        dist.destroy_process_group()
        logger.info("Distributed process group destroyed")


def load_pretrained_model(config: TrainingConfig):
    """Load pretrained model"""
    logger.info(f"Loading model configuration from {config.model_name_or_path}")
    
    # Create model config
    model_config = SeamlessM4Tv2Config()
    
    # Get rank for logging (default to 0 if not set)
    rank = getattr(config, 'local_rank', 0)
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
    
    # Check if model exists locally
    local_model_path = config.model_name_or_path
    

    # Load pretrained weights using from_pretrained()
    logger.info(f"Loading pretrained weights from {local_model_path}")
    try:
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            local_model_path,
            config=model_config,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
    except Exception as e:
        logger.error(f"Failed to load model from {local_model_path}: {e}")
        logger.info("Attempting to load directly from HuggingFace...")
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            config.hf_repo_id,
            config=model_config,
            cache_dir="hf_models/X-Text-seamless-m4t-v2-large/",
            token=os.getenv("HF_TOKEN"),
            low_cpu_mem_usage=False,
        )

    teacher_model = None
    if config.use_kd:
        logger.info("Loading teacher model directly from HuggingFace...")
        teacher_model = SeamlessM4Tv2ForTextToText.from_pretrained(
            config.hf_repo_id,
            config=model_config,
            cache_dir="hf_models/X-Text-seamless-m4t-v2-large/",
            token=os.getenv("HF_TOKEN"),
            low_cpu_mem_usage=False,
        )
        logger.info(f"✓ Teacher model loaded from HuggingFace")

    model.tie_weights()

    return model, model_config, teacher_model


def _enable_gradient_checkpointing(model: nn.Module):
    """Enable gradient checkpointing for memory efficiency"""
    logger.info("Enabling gradient checkpointing")
    
    if hasattr(model.speech_encoder, 'gradient_checkpointing_enable'):
        model.speech_encoder.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled for speech_encoder")
    
    if hasattr(model.text_decoder, 'gradient_checkpointing_enable'):
        model.text_decoder.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled for text_decoder")
    
    if hasattr(model.text_encoder, 'gradient_checkpointing_enable'):
        model.text_encoder.gradient_checkpointing_enable()
        logger.info("✓ Gradient checkpointing enabled for text_encoder")


def wrap_model_with_fsdp(
    model: nn.Module,
    config: TrainingConfig,
    model_config,
    rank: int,
) -> nn.Module:
    """
    Wrap model with FSDP for distributed training.
    
    Args:
        model: The model to wrap
        config: Training configuration
        model_config: Model configuration
        rank: Process rank
        
    Returns:
        FSDP-wrapped model (or original model if FSDP not enabled)
    """
    if not config.use_fsdp or config.world_size == 1:
        logger.info("FSDP not enabled or single GPU training, returning unwrapped model")
        return model
    
    # Get rank for logging
    rank = getattr(config, 'local_rank', 0)
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
    
    logger.info("Wrapping model with FSDP")
    log_memory_stats("Before FSDP wrap", rank=rank)
    
    # Get sharding strategy
    sharding_strategy = FSDPStudentConfig.SHARDING_STRATEGIES.get(
        config.sharding_strategy,
        FSDPStudentConfig.SHARDING_STRATEGIES["FULL_SHARD"]
    )
    logger.info(f"Sharding strategy: {config.sharding_strategy}")
    
    # Get mixed precision policy
    mixed_precision_policy = None
    if config.use_mixed_precision:
        mixed_precision_policy = FSDPStudentConfig.get_mixed_precision_policy(
            config.mixed_precision_dtype
        )
        logger.info(f"Using mixed precision: {config.mixed_precision_dtype}")
    
    # Get auto wrap policy
    auto_wrap_policy = FSDPStudentConfig.get_auto_wrap_policy(model_config)
    
    # CPU offload config
    cpu_offload_config = CPUOffload(offload_params=True) if config.cpu_offload else None
    if config.cpu_offload:
        logger.info("CPU offload enabled")
    

    model = FSDP(
        model,
        sharding_strategy=sharding_strategy,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        backward_prefetch=BackwardPrefetch.BACKWARD_POST,
        cpu_offload=cpu_offload_config,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
    )
    
    logger.info(f"✓ Model wrapped with FSDP")
    log_memory_stats("After FSDP wrap", rank=rank)
    print_memory_summary(rank=rank)
    
    return model


def wrap_teacher_model_with_fsdp(
    teacher_model: nn.Module,
    config: TrainingConfig,
    model_config,
    rank: int,
) -> nn.Module:
    """
    Wrap teacher model with FSDP for inference.
    
    Args:
        teacher_model: The teacher model to wrap
        config: Training configuration
        model_config: Model configuration
        rank: Process rank
        
    Returns:
        FSDP-wrapped teacher model (or original teacher model if FSDP not enabled)
    """
    if teacher_model is None:
        return None
    
    if not config.use_fsdp_teacher or config.world_size == 1:
        logger.info("FSDP not enabled or single GPU training, returning unwrapped model")
        return teacher_model
    
    # Get rank for logging
    rank = getattr(config, 'local_rank', 0)
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
    
    logger.info("Wrapping model with FSDP")
    log_memory_stats("Before FSDP wrap", rank=rank)
    
    # Get sharding strategy
    sharding_strategy = FSDPTeacherConfig.SHARDING_STRATEGIES.get(
        config.sharding_strategy_teacher,
        FSDPTeacherConfig.SHARDING_STRATEGIES["FULL_SHARD"]
    )
    logger.info(f"Sharding strategy: {config.sharding_strategy_teacher}")
    
    # Get mixed precision policy
    mixed_precision_policy = None
    if config.use_mixed_precision_teacher:
        mixed_precision_policy = FSDPTeacherConfig.get_mixed_precision_policy_teacher(
            config.mixed_precision_dtype_teacher
        )
        logger.info(f"Using mixed precision: {config.mixed_precision_dtype_teacher}")
    
    # Get auto wrap policy
    auto_wrap_policy = FSDPTeacherConfig.get_auto_wrap_policy_teacher(model_config)
    
    # CPU offload config
    cpu_offload_config = CPUOffload(offload_params=True) if config.cpu_offload_teacher else None
    if config.cpu_offload:
        logger.info("CPU offload enabled")
    

    teacher_model = FSDP(
        teacher_model,
        sharding_strategy=sharding_strategy,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        cpu_offload=cpu_offload_config,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
    )
    
    logger.info(f"✓ Teacher model wrapped with FSDP")
    log_memory_stats("After FSDP wrap teacher model", rank=rank)
    print_memory_summary(rank=rank)
    
    return teacher_model

