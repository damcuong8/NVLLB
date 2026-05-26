"""
Configuration classes for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

from dataclasses import dataclass, field
from typing import Optional, Union
import importlib

from torch.distributed.fsdp import (
    ShardingStrategy,
    MixedPrecision,
    BackwardPrefetch,
    CPUOffload,
)
from functools import partial
import torch
import torch.nn as nn


@dataclass
class TrainingConfig:
    """Configuration for training hyperparameters with curriculum learning"""
    
    # Model configuration
    model_name_or_path: str = "/home/uet/cuongdam/S2T/hf_models/seamless-m4t-v2-large/models--facebook--seamless-m4t-v2-large/snapshots/5f8cc790b19fc3f67a61c105133b20b34e3dcb76"  # Local path to model
    hf_repo_id: str = "facebook/seamless-m4t-v2-large"
    model_module_name: str = "seamlessm4t_v2"
    is_pretrained: bool = True
    hf_cache_dir: Optional[str] = None
    force_download: bool = False

    # Training hyperparameters
    num_epochs: int = 6.0
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 12
    max_grad_norm: float = 2.0
    weight_decay_speech_encoder: float = 0.001
    weight_decay_text_decoder: float = 0.01
    use_weight_decay_schedule: bool = True  # Linearly decay weight decay over total steps
    weight_decay_end: float = 0.0  # Final weight decay at the last training step
    
    # Adam optimizer configuration
    adam_beta1: float = 0.9
    adam_beta2: float = 0.95
    adam_eps: float = 1e-8

    # Muon optimizer configuration
    muon_momentum: float = 0.95  # Momentum for Muon update
    muon_ns_steps: int = 5  # Polar express iterations
    muon_betas: tuple[float, float] = (0.95, 0.95)  # (beta1 placeholder, beta2 used by Muon)
    
    
    # Data configuration
    max_audio_length: int = 45 # seconds
    max_text_length: int = None  # tokens
    excel_paths: list[str] = field(default_factory=lambda: [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/split_results/train_split.csv",
    ])
    audio_col: str = "Audio_path"
    vie_col: str = "Tiếng Việt"
    eng_col: str = "Tiếng Anh"

    use_augmentation: bool = False
    use_spec_augment: bool = False

    # Audio augmentation parameters (Audiomentations)
    noise_dir: str = "data_aug/musan"
    rir_dir: str = "data_aug/rir_noises"
    aug_noise_prob: float = 0.6
    aug_rir_prob: float = 0.5
    aug_pitch_prob: float = 0.5

    # SpecAugment parameters
    spec_augment_freq_mask_width: int = 27
    spec_augment_n_freq_mask: int = 2
    spec_augment_time_mask_width: int = 80
    spec_augment_n_time_mask: int = 2

    # Curriculum Learning - Stage Configuration
    enable_curriculum: bool = True
    
    # Stage A: Encoder-only (decoder frozen)
    stage_a_steps: Optional[int] = None
    encoder_lr: float = 3e-4
    
    # Stage A auto-calculation constants
    min_stage_a_steps: int = None
    stage_a_ratio: float = 0.67  # % of total steps
    
    # Stage B: Unfreeze top-k decoder layers (progressive, 6 rounds)
    stage_b_steps: Optional[int] = None
    min_stage_b_steps: int = None
    stage_b_ratio: float = 0.33  # % of total steps
    num_stage_b_rounds: int = None
    unfreeze_top_k: int = 4
    decoder_lr: float = 1e-4
    
    use_layer_wise_lr_decay: bool = False
    layer_wise_lr_decay_rate: float = 0.9
    
    use_kd: bool = False
    use_token_kd: bool = False
    use_encoder_kd: bool = False

    tau_dkd: float = 1.2  # Temperature for DKD softmax / Hinton tau^2 scaling
    tau_dtkd: float = 3.0  # Base T in DTKD (scales per-sample dynamic T_stu, T_tea)

    # DKD (Decoupled KD): alpha*TCKD + beta*NCKD, scaled by tau^2 in loss code
    dkd_alpha: float = 1.0  # Weight for target-class term (TCKD)
    dkd_beta: float = 1.0  # Weight for non-target term (NCKD) when dkd_beta_adaptive is False
    dkd_beta_adaptive: bool = True  # If True, beta is interpolated from teacher margin (top1-top2)
    dkd_beta_min: float = 1.0
    dkd_beta_max: float = 8.0

    # Optional dynamic-temperature KL on top of DKD (see compute_DTKD_loss in utils)
    dtkd_weight: float = 1.0  # 0.0 disables; multiply DTKD scalar before adding to DKD loss
    return_kd_stats: bool = False  # Return KD stats dict for logging/monitoring

    encoder_kd_alpha: float = 2.0
    kd_alpha_stage_a: float = 0.6
    kd_alpha_stage_b: float = 0.6
    kd_alpha_stage_c_start: float = 0.6
    kd_alpha_stage_c_end: float = 0.6
    weight_ce: float = 1.0
    label_smoothing: float = 0.0
    
    # FSDP configuration
    use_fsdp: bool = False
    sharding_strategy: str = "FULL_SHARD"  # FULL_SHARD, SHARD_GRAD_OP, NO_SHARD
    cpu_offload: bool = False  # Disabled to avoid CPU/CUDA mismatch during evaluation
    use_mixed_precision: bool = False
    mixed_precision_dtype: str = "fp16"  # fp16 or bf16

    use_amp: bool = True
    amp_dtype: str = "bf16"

    # FSDP teacher configuration
    use_fsdp_teacher: bool = False
    sharding_strategy_teacher: str = "FULL_SHARD"
    cpu_offload_teacher: bool = False
    use_mixed_precision_teacher: bool = False
    mixed_precision_dtype_teacher: str = "fp16"
    
    use_torch_compile: bool = True
    torch_compile_backend: str = "inductor"
    torch_compile_mode: str = "default"
    torch_compile_fullgraph: bool = False
    torch_compile_dynamic: bool = True
    
    use_torch_compile_teacher: bool = True
    torch_compile_backend_teacher: str = "inductor"
    torch_compile_mode_teacher: str = "default"
    torch_compile_fullgraph_teacher: bool = False
    torch_compile_dynamic_teacher: bool = True
    
    # Checkpointing
    output_dir: str = "./output"
    checkpoint_dir: Optional[str] = None
    save_steps: int = 300
    save_total_limit: int = 2
    resume_from_checkpoint: Optional[str] = "/home/uet/cuongdam/S2T/seamlessM4T_v2_muon/output/checkpoints/checkpoint-300"
    save_full_model: bool = True
    save_optimizer_state: bool = True
    save_best_checkpoints: bool = True
    best_checkpoint_metrics: list[str] = field(default_factory=lambda: ["bleu", "chrf_plus"])
    best_checkpoint_weights: dict[str, float] = field(default_factory=dict)
    
    # Logging
    logging_steps: int = 2
    use_wandb: bool = True
    wandb_project: str = "seamlessm4t-v2-finetuning-S2T"
    wandb_run_name: Optional[str] = None
    wandb_save_checkpoints: bool = False
    
    # Hugging Face Hub configuration
    use_hf_hub: bool = False
    hf_hub_repo_id: Optional[str] = "cuong06/seamlessm4t-v2-bahnar-finetuned"
    hf_hub_token: Optional[str] = None
    hf_hub_private: bool = False
    
    # Evaluation settings
    eval_steps: int = 600
    eval_at_start: bool = False
    eval_after_stage: bool = False
    eval_dataset_paths: list[Union[str, list[str]]] = field(default_factory=lambda: [
        [
            "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/val_split.csv",
            "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/oneway_radio/oneway_merged.csv"
        ],
    ])
    eval_combine_paths: bool = True
    eval_audio_col: str = "Audio_path"
    eval_batch_size: int = 8
    eval_beam_size: int = 1
    eval_max_samples_periodic: int = 3000
    eval_max_samples_final: Optional[int] = None
    
    # Optimization - Gradient Checkpointing
    gradient_checkpointing: bool = True
    gradient_checkpointing_speech_encoder: bool = True
    gradient_checkpointing_text_decoder: bool = True
    gradient_checkpointing_text_encoder: bool = True
    
    min_warmup_steps: int = 100
    warmup_ratio: float = 0.06
    min_lr_ratio: float = 0.05
    
    seed: int = 42
    
    # Distributed
    local_rank: int = -1
    world_size: int = 2
    
    @property
    def weight_kd(self):
        """Backward compatibility - returns stage A alpha by default"""
        return self.kd_alpha_stage_a
    
    def calculate_stage_steps(self, total_training_steps: int) -> tuple[int, int, int]:
        """
        Calculate steps for each stage based on total training steps
        
        Args:
            total_training_steps: Total number of training steps
            
        Returns:
            Tuple of (stage_a_steps, stage_b_steps, stage_c_steps)
        """
        # Stage A: auto-calculate if not set
        if self.stage_a_steps is None:
            min_a = self.min_stage_a_steps if self.min_stage_a_steps is not None else 0
            stage_a_steps = max(min_a, int(self.stage_a_ratio * total_training_steps))
        else:
            stage_a_steps = self.stage_a_steps
        
        # Stage B: auto-calculate if not set
        if self.stage_b_steps is None:
            min_b = self.min_stage_b_steps if self.min_stage_b_steps is not None else 0
            stage_b_steps = max(min_b, int(self.stage_b_ratio * total_training_steps))
        else:
            stage_b_steps = self.stage_b_steps
        
        # Stage C: remainder
        stage_c_steps = max(0, total_training_steps - stage_a_steps - stage_b_steps)
        
        return stage_a_steps, stage_b_steps, stage_c_steps


@dataclass
class FSDPStudentConfig:
    """FSDP-specific student configuration"""
    
    # Sharding strategies
    SHARDING_STRATEGIES = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
    }
    
    @staticmethod
    def get_mixed_precision_policy(dtype: str = "fp16"):
        """Get mixed precision policy for FSDP"""
        if dtype == "bf16":
            return MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
        elif dtype == "fp16":
            return MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )
        else:
            return None
    
    @staticmethod
    def get_auto_wrap_policy(model_config, model_module_name: str = "speech2text_model_v2"):
        """Get auto wrap policy for transformer layers"""
        model_module = importlib.import_module(model_module_name)
        SeamlessM4Tv2ConformerEncoderLayer = getattr(model_module, "SeamlessM4Tv2ConformerEncoderLayer")
        SeamlessM4Tv2EncoderLayer = getattr(model_module, "SeamlessM4Tv2EncoderLayer")
        SeamlessM4Tv2DecoderLayer = getattr(model_module, "SeamlessM4Tv2DecoderLayer")
        
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        
        return partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={
                SeamlessM4Tv2ConformerEncoderLayer,
                SeamlessM4Tv2EncoderLayer,
                SeamlessM4Tv2DecoderLayer,
            },
        )


@dataclass
class FSDPTeacherConfig:
    """FSDP-specific teacher configuration"""
    
    # Sharding strategies
    SHARDING_STRATEGIES = {
        "FULL_SHARD": ShardingStrategy.FULL_SHARD,
        "SHARD_GRAD_OP": ShardingStrategy.SHARD_GRAD_OP,
        "NO_SHARD": ShardingStrategy.NO_SHARD,
        "HYBRID_SHARD": ShardingStrategy.HYBRID_SHARD,
    }
    
    @staticmethod
    def get_mixed_precision_policy_teacher(dtype: str = "fp16"):
        """Get mixed precision policy for FSDP"""
        if dtype == "bf16":
            return MixedPrecision(
                param_dtype=torch.bfloat16,
                reduce_dtype=torch.bfloat16,
                buffer_dtype=torch.bfloat16,
            )
        elif dtype == "fp16":
            return MixedPrecision(
                param_dtype=torch.float16,
                reduce_dtype=torch.float16,
                buffer_dtype=torch.float16,
            )
        else:
            return None
    
    @staticmethod
    def get_auto_wrap_policy_teacher(model_config, model_module_name: str = "speech2text_model_v2"):
        """Get auto wrap policy for transformer layers"""
        model_module = importlib.import_module(model_module_name)
        SeamlessM4Tv2Encoder = getattr(model_module, "SeamlessM4Tv2Encoder")
        SeamlessM4Tv2Decoder = getattr(model_module, "SeamlessM4Tv2Decoder")
        
        from torch.distributed.fsdp.wrap import transformer_auto_wrap_policy
        
        return partial(
            transformer_auto_wrap_policy,
            transformer_layer_cls={
                SeamlessM4Tv2Encoder,
                SeamlessM4Tv2Decoder,
            },
        )