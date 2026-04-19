"""
Configuration classes for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

from dataclasses import dataclass, field
from typing import Optional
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
    hf_repo_id: str = "facebook/seamless-m4t-v2-large"  # HuggingFace repo ID for download
    model_module_name: str = "seamlessm4t_v2"  # Python module containing SeamlessM4T model classes
    is_pretrained: bool = True  # True if loading pretrained weights, False if from scratch
    hf_cache_dir: Optional[str] = None  # Cache directory for HuggingFace models (auto-detect Kaggle if None)
    force_download: bool = False  # Force re-download even if local model exists

    # Attention-residual: initial logit for sigmoid gate mixing cached blocks vs partial stream
    attn_res_mix_gate_logit_init: float = -8.0
    
    # Training hyperparameters
    num_epochs: int = 6.0
    per_device_train_batch_size: int = 8
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    weight_decay: float = 0.01  # Initial weight decay
    use_weight_decay_schedule: bool = True  # Linearly decay weight decay over total steps
    weight_decay_end: float = 0.0  # Final weight decay at the last training step
    
    # Adam optimizer configuration
    adam_beta1: float = 0.9  # Beta1 for Adam optimizer
    adam_beta2: float = 0.95  # Beta2 for Adam optimizer
    adam_eps: float = 1e-8  # Epsilon for Adam optimizer
    
    # Muon optimizer configuration
    muon_momentum: float = 0.95  # Momentum for Muon update
    muon_ns_steps: int = 5  # Polar express iterations
    muon_betas: tuple[float, float] = (0.95, 0.95)  # (beta1 placeholder, beta2 used by Muon)
    
    # Data configuration
    max_audio_length: int = 45 # seconds
    max_text_length: int = None  # tokens
    excel_paths: list[str] = field(default_factory=lambda: [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/split_results/train_split.csv",
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/train_split.csv"
    ])
    audio_col: str = "Audio_path"
    vie_col: str = "Tiếng Việt"
    eng_col: str = "Tiếng Anh"

    use_augmentation: bool = False
    use_spec_augment: bool = False

    # Curriculum Learning - Stage Configuration
    enable_curriculum: bool = True  # Enable 3-stage training
    
    # Stage A: Encoder-only (decoder frozen) - CRITICAL for low-resource speech
    stage_a_steps: Optional[int] = None  # Auto: max(5000, 0.05 * total_steps); recommend 0.4-0.6 for low-resource
    encoder_lr: float = 8e-5  # HIGH LR: Encoder needs to learn new language from scratch
    
    # Stage A auto-calculation constants
    min_stage_a_steps: int = None
    stage_a_ratio: float = 0.95  # % of total steps
    
    # Stage B: Unfreeze top-k decoder layers (progressive, 6 rounds)
    stage_b_steps: Optional[int] = None  # If None, compute from ratio below
    min_stage_b_steps: int = None
    stage_b_ratio: float = 0.05  # 30% of total steps
    num_stage_b_rounds: int = None  # Number of rounds to progressively unfreeze
    unfreeze_top_k: int = 4  # Number of top decoder layers to unfreeze progressively
    decoder_lr: float = 3e-6  # LOW LR: ~10x lower than encoder to preserve Vietnamese knowledge
    
    # Stage C: Full decoder unfrozen - Fine-tuning phase
    use_layer_wise_lr_decay: bool = False  # ENABLE: Protect deeper layers with even lower LR
    layer_wise_lr_decay_rate: float = 0.9  # Each lower layer *= this rate (layer 0 gets lowest LR)
    
    # Knowledge Distillation (T2T teacher -> S2T student)
    use_kd: bool = True  # Load/run teacher; must be True if any KD branch is used
    use_token_kd: bool = True  # If False: skip token DKD/DTKD and teacher forward unless encoder KD needs it
    use_encoder_kd: bool = False

    tau_dkd: float = 1.0  # Temperature for DKD softmax / Hinton tau^2 scaling
    tau_dtkd: float = 3.0  # Base T in DTKD (scales per-sample dynamic T_stu, T_tea)

    # DKD (Decoupled KD): alpha*TCKD + beta*NCKD, scaled by tau^2 in loss code
    dkd_alpha: float = 1.0  # Weight for target-class term (TCKD)
    dkd_beta: float = 1.0  # Weight for non-target term (NCKD) when dkd_beta_adaptive is False
    dkd_beta_adaptive: bool = False  # If True, beta is interpolated from teacher margin (top1-top2)
    dkd_beta_min: float = 1.0
    dkd_beta_max: float = 8.0

    # Optional dynamic-temperature KL on top of DKD (see compute_DTKD_loss in utils)
    dtkd_weight: float = 0.0  # 0.0 disables; multiply DTKD scalar before adding to DKD loss

    encoder_kd_alpha: float = 2.0
    kd_alpha_stage_a: float = 1.0 # KD weight in stage A
    kd_alpha_stage_b: float = 1.0  # KD weight in stage B
    kd_alpha_stage_c_start: float = 1.0  # KD weight at start of stage C
    kd_alpha_stage_c_end: float = 0.5  # KD weight at end of stage C
    weight_ce: float = 1.0  # CE loss weight (constant)
    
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
    mixed_precision_dtype_teacher: str = "fp16"  # fp16 or bf16
    
    # Torch.compile (PyTorch 2.x)
    use_torch_compile: bool = True
    torch_compile_backend: str = "inductor"
    torch_compile_mode: str = "default"
    torch_compile_fullgraph: bool = False
    torch_compile_dynamic: bool = True
    
    # Torch.compile for teacher model (separate from student)
    use_torch_compile_teacher: bool = True
    torch_compile_backend_teacher: str = "inductor"
    torch_compile_mode_teacher: str = "default"
    torch_compile_fullgraph_teacher: bool = False
    torch_compile_dynamic_teacher: bool = True
    
    # Checkpointing
    output_dir: str = "./output"  # Directory for logs and outputs
    checkpoint_dir: Optional[str] = None  # Directory for local checkpoints (if None, uses output_dir/checkpoints)
    save_steps: int = 500
    save_total_limit: int = 2
    resume_from_checkpoint: Optional[str] = "/home/uet/cuongdam/S2T/seamlessM4T_v2_muon/output/checkpoints/checkpoint-2500"
    save_full_model: bool = True  # If True, save entire model including frozen text_encoder (~12GB). If False, only trainable parts (~10GB)
    save_optimizer_state: bool = True  # If False, only save model weights (much smaller, ~5GB, but can't resume training)
    
    # Logging
    logging_steps: int = 2
    use_wandb: bool = True
    wandb_project: str = "seamlessm4t-v2-finetuning-S2T"
    wandb_run_name: Optional[str] = None
    wandb_save_checkpoints: bool = False  # Upload checkpoints to wandb as artifacts
    
    # Hugging Face Hub configuration
    use_hf_hub: bool = False  # Upload checkpoints to HF Hub (saves disk space)
    hf_hub_repo_id: Optional[str] = "cuong06/seamlessm4t-v2-bahnar-finetuned" # e.g., "username/model-name"
    hf_hub_token: Optional[str] = None  # HF token (if None, uses HF_TOKEN env var)
    hf_hub_private: bool = False  # Make repo private
    
    # Evaluation settings
    eval_steps: int = 1000  # Evaluate every N steps
    eval_at_start: bool = False  # Evaluate before training starts
    eval_after_stage: bool = False  # Evaluate after each curriculum stage
    eval_dataset_paths: list[str] = field(default_factory=lambda: [
        "/home/uet/cuongdam/S2T/Bahnar_data/final_dataset/split_results/val_split.csv"
    ])
    eval_combine_paths: bool = True  # If True, concatenate all eval CSVs and run one evaluation pass per step
    eval_audio_col: str = "Audio_path"  # Column for audio files (use "Audio_path" instead of "source")
    eval_batch_size: int = 8 # Batch size for evaluation (typically 1 for beam search)
    eval_beam_size: int = 1  # Beam size for beam search during evaluation
    eval_max_samples_periodic: int = 3000  # Max samples for periodic evaluation (fast)
    eval_max_samples_final: Optional[int] = None  # Max samples for final evaluation (all)
    
    # Optimization - Gradient Checkpointing
    gradient_checkpointing: bool = True  # ✅ Master switch: BẬT để giảm 50-70% peak memory
    gradient_checkpointing_speech_encoder: bool = True  # Enable for speech_encoder (recommended: True)
    gradient_checkpointing_text_decoder: bool = True  # Enable for text_decoder (recommended: False for speed)
    gradient_checkpointing_text_encoder: bool = True  # Enable for text_encoder (recommended: False for speed)

    # Debugging / instrumentation
    debug_print_masks: bool = True  # Print attention/label masks during training
    debug_mask_steps: int = 2  # Number of initial steps per stage to log masks
    debug_mask_max_examples: int = 2  # Number of samples to preview per mask
    debug_mask_max_tokens: int = 60  # Number of time/token steps to preview per sample
    
    # Scheduler configuration (GLOBAL - applies to entire training across all stages)
    min_warmup_steps: int = 100  # Minimum warmup steps (fallback if warmup_ratio * total_steps < this)
    warmup_ratio: float = 0.05  # Warmup ratio relative to TOTAL training steps (all stages)
    min_lr_ratio: float = 0.05  # Minimum LR ratio for cosine scheduler (LR decays to base_lr * min_lr_ratio)
    
    # Random seed
    seed: int = 42
    
    # Distributed
    local_rank: int = -1
    world_size: int = 2
    
    # LoRA configuration (for PEFT training)
    use_lora: bool = False  # Enable LoRA training
    lora_r: int = 8  # LoRA rank
    lora_alpha: int = 16  # LoRA alpha (scaling factor)
    lora_dropout: float = 0.1  # LoRA dropout
    lora_target_modules: list = field(default_factory=lambda: [
        "q_proj", "k_proj", "v_proj", "out_proj",  # Attention modules (SeamlessM4T uses out_proj, not o_proj)
        "fc1", "fc2",  # FeedForward modules (SeamlessM4T uses fc1/fc2, not gate_proj/up_proj/down_proj)
    ])  # Target modules for LoRA
    lora_bias: str = "none"  # LoRA bias: "none", "all", or "lora_only"
    lora_task_type: str = "SEQ_2_SEQ_LM"  # Task type for LoRA (SEQ_2_SEQ_LM for speech-to-text)
    
    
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