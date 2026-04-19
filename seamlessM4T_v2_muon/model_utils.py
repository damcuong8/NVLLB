"""
Model utilities for SeamlessM4T v2 training
Handles model creation, FSDP wrapping, and distributed setup
"""

import os
import sys
import logging
import importlib
from functools import partial

import torch
import torch.nn as nn
import torch.distributed as dist
from torch.distributed.fsdp import (
    FullyShardedDataParallel as FSDP,
    BackwardPrefetch,
    CPUOffload,
)

from seamless_m4t_v2_config import SeamlessM4Tv2Config
from configs import TrainingConfig, FSDPStudentConfig, FSDPTeacherConfig


logger = logging.getLogger(__name__)


def _load_model_classes(module_name: str):
    """Load model classes from a configurable Python module path."""
    # Ensure local model files are importable even when launch cwd is elsewhere.
    local_module_dir = os.path.dirname(os.path.abspath(__file__))
    if local_module_dir not in sys.path:
        sys.path.insert(0, local_module_dir)

    try:
        model_module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ImportError(
            f"Cannot import model module '{module_name}'. "
            "Please check TrainingConfig.model_module_name."
        ) from exc

    try:
        s2t_cls = getattr(model_module, "SeamlessM4Tv2ForSpeechToText")
        t2t_cls = getattr(model_module, "SeamlessM4Tv2ForTextToText")
    except AttributeError as exc:
        raise AttributeError(
            f"Module '{module_name}' must define "
            "'SeamlessM4Tv2ForSpeechToText' and 'SeamlessM4Tv2ForTextToText'."
        ) from exc

    return s2t_cls, t2t_cls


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
    model_module_name = getattr(config, "model_module_name", "speech2text_model_v2")
    model_s2t_cls, model_t2t_cls = _load_model_classes(model_module_name)
    logger.info("Using model classes from module: %s", model_module_name)
    
    # Create model config
    model_config = SeamlessM4Tv2Config()
    model_config.attn_res_mix_gate_logit_init = float(config.attn_res_mix_gate_logit_init)
    
    # DEBUG: Print config values to verify custom modifications
    logger.info("="*80)
    logger.info("🔍 DEBUG: Model Config Values (from SeamlessM4Tv2Config class)")
    logger.info("="*80)
    logger.info(f"  encoder_layerdrop: {model_config.encoder_layerdrop}")
    logger.info(f"  decoder_layerdrop: {model_config.decoder_layerdrop}")
    logger.info(f"  speech_encoder_dropout: {model_config.speech_encoder_dropout}")
    logger.info(f"  speech_encoder_layerdrop: {model_config.speech_encoder_layerdrop}")
    logger.info("="*80)
    
    # Get rank for logging (default to 0 if not set)
    rank = getattr(config, 'local_rank', 0)
    if 'RANK' in os.environ:
        rank = int(os.environ['RANK'])
    
    # Load pretrained weights using from_pretrained()
    logger.info("Loading pretrained weights!")
    hf_token = os.getenv("HF_TOKEN") or None

    # Prefer local snapshot path to avoid re-downloading.
    # `cache_dir` is NOT a "load from here" directory; it's where HF stores its own cache.
    pretrained_source = config.hf_repo_id
    local_snapshot = getattr(config, "model_name_or_path", None)
    if local_snapshot and os.path.isdir(local_snapshot):
        pretrained_source = local_snapshot

    hf_cache_dir = getattr(config, "hf_cache_dir", None)
    force_download = bool(getattr(config, "force_download", False))
    local_files_only = (pretrained_source == local_snapshot) and (not force_download)

    logger.info(
        "from_pretrained source=%s local_files_only=%s cache_dir=%s force_download=%s",
        pretrained_source,
        local_files_only,
        hf_cache_dir,
        force_download,
    )

    model = model_s2t_cls.from_pretrained(
        pretrained_source,
        config=model_config,
        cache_dir=hf_cache_dir,
        token=None if local_files_only else hf_token,
        low_cpu_mem_usage=False,
        local_files_only=local_files_only,
        force_download=force_download,
    )
    
    # DEBUG: Verify config values in loaded model
    logger.info("="*80)
    logger.info("🔍 DEBUG: Model Config Values (from loaded model.config)")
    logger.info("="*80)
    logger.info(f"  encoder_layerdrop: {model.config.encoder_layerdrop}")
    logger.info(f"  decoder_layerdrop: {model.config.decoder_layerdrop}")
    logger.info(f"  speech_encoder_dropout: {model.config.speech_encoder_dropout}")
    logger.info(f"  speech_encoder_layerdrop: {model.config.speech_encoder_layerdrop}")
    
    # DEBUG: Check actual dropout values in speech_encoder if accessible
    if hasattr(model, 'speech_encoder') and model.speech_encoder is not None:
        logger.info("\n  Speech Encoder Structure:")
        if hasattr(model.speech_encoder, 'config'):
            logger.info(f"    speech_encoder.config.dropout: {getattr(model.speech_encoder.config, 'dropout', 'N/A')}")
        # Try to find dropout in layers
        if hasattr(model.speech_encoder, 'layers') and len(model.speech_encoder.layers) > 0:
            first_layer = model.speech_encoder.layers[0]
            if hasattr(first_layer, 'dropout'):
                logger.info(f"    First layer dropout: {first_layer.dropout}")
            if hasattr(first_layer, 'dropout_module'):
                logger.info(f"    First layer dropout_module: {first_layer.dropout_module}")
    logger.info("="*80)

    teacher_model = None
    if config.use_kd:
        logger.info("Loading teacher model!")
        hf_token = os.getenv("HF_TOKEN") or None
        teacher_model = model_t2t_cls.from_pretrained(
            pretrained_source,
            config=model_config,
            cache_dir=hf_cache_dir,
            token=None if local_files_only else hf_token,
            low_cpu_mem_usage=False,
            local_files_only=local_files_only,
            force_download=force_download,
        )
        logger.info(f"✓ Teacher model loaded!")

    return model, model_config, teacher_model


def _enable_gradient_checkpointing(model: nn.Module, config):
    """
    Enable gradient checkpointing for specified components based on config.
    
    Args:
        model: The model to enable gradient checkpointing for
        config: TrainingConfig with gradient_checkpointing flags
    """
    if not config.gradient_checkpointing:
        logger.info("Gradient checkpointing is disabled (master switch is off)")
        return
    
    logger.info("Configuring gradient checkpointing based on config:")
    logger.info(f"  speech_encoder: {config.gradient_checkpointing_speech_encoder}")
    logger.info(f"  text_decoder: {config.gradient_checkpointing_text_decoder}")
    logger.info(f"  text_encoder: {config.gradient_checkpointing_text_encoder}")
    
    # Speech encoder
    if config.gradient_checkpointing_speech_encoder:
        if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'gradient_checkpointing_enable'):
            model.speech_encoder.gradient_checkpointing_enable()
            logger.info("✓ Gradient checkpointing enabled for speech_encoder")
        else:
            logger.warning("speech_encoder does not support gradient_checkpointing_enable()")
    else:
        if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'gradient_checkpointing_disable'):
            model.speech_encoder.gradient_checkpointing_disable()
            logger.info("✓ Gradient checkpointing disabled for speech_encoder")
    
    # Text decoder
    if config.gradient_checkpointing_text_decoder:
        if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'gradient_checkpointing_enable'):
            model.text_decoder.gradient_checkpointing_enable()
            logger.info("✓ Gradient checkpointing enabled for text_decoder")
        else:
            logger.warning("text_decoder does not support gradient_checkpointing_enable()")
    else:
        if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'gradient_checkpointing_disable'):
            model.text_decoder.gradient_checkpointing_disable()
            logger.info("✓ Gradient checkpointing disabled for text_decoder")
    
    # Text encoder
    if config.gradient_checkpointing_text_encoder:
        if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'gradient_checkpointing_enable'):
            model.text_encoder.gradient_checkpointing_enable()
            logger.info("✓ Gradient checkpointing enabled for text_encoder")
        else:
            logger.warning("text_encoder does not support gradient_checkpointing_enable()")
    else:
        if hasattr(model, 'text_encoder') and hasattr(model.text_encoder, 'gradient_checkpointing_disable'):
            model.text_encoder.gradient_checkpointing_disable()
            logger.info("✓ Gradient checkpointing disabled for text_encoder")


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
    auto_wrap_policy = FSDPStudentConfig.get_auto_wrap_policy(
        model_config,
        model_module_name=getattr(config, "model_module_name", "speech2text_model_v2"),
    )
    
    # CPU offload config
    cpu_offload_config = CPUOffload(offload_params=True) if config.cpu_offload else None
    if config.cpu_offload:
        logger.info("CPU offload enabled")
    
    # Choose backward_prefetch based on gradient checkpointing
    # BACKWARD_PRE is better with gradient checkpointing (recomputation overhead)
    # BACKWARD_POST is better without gradient checkpointing (standard case)
    if config.gradient_checkpointing:
        backward_prefetch = BackwardPrefetch.BACKWARD_PRE
        logger.info("Using BACKWARD_PRE prefetch (optimized for gradient checkpointing)")
    else:
        backward_prefetch = BackwardPrefetch.BACKWARD_POST
        logger.info("Using BACKWARD_POST prefetch (standard)")

    model = FSDP(
        model,
        sharding_strategy=sharding_strategy,
        auto_wrap_policy=auto_wrap_policy,
        mixed_precision=mixed_precision_policy,
        backward_prefetch=backward_prefetch,
        cpu_offload=cpu_offload_config,
        device_id=torch.cuda.current_device(),
        limit_all_gathers=True,
        use_orig_params=True,
    )
    
    logger.info(f"✓ Model wrapped with FSDP")
    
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
    auto_wrap_policy = FSDPTeacherConfig.get_auto_wrap_policy_teacher(
        model_config,
        model_module_name=getattr(config, "model_module_name", "speech2text_model_v2"),
    )
    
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
        use_orig_params=False,
    )
    
    logger.info(f"✓ Teacher model wrapped with FSDP")
    
    return teacher_model

