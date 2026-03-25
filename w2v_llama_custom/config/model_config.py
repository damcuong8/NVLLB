"""Configuration dataclasses for training."""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List


@dataclass
class ModelConfig:
    """Model configuration."""
    name: str = "omniASR_LLM_300M_v2"
    load_from_checkpoint: Optional[str] = None


@dataclass
class ColumnConfig:
    """Column names for CSV dataset."""
    audio: str = "Audio_path"
    target_text: str = "Tiếng Việt"
    source_text: str = "Tiếng BaNa"


@dataclass
class DataConfig:
    """Data configuration."""
    train_manifest: str = ""
    valid_manifest: str = ""
    tokenizer_name: str = "omniASR_tokenizer_written_v2"
    
    columns: ColumnConfig = field(default_factory=ColumnConfig)
    audio_prefix: Optional[str] = None
    
    # Audio processing
    sample_rate: int = 16000
    normalize_audio: bool = True
    min_audio_len: int = 16000
    max_audio_len: int = 720_000
    max_audio_seconds: Optional[float] = None
    
    # Batching
    batch_size: int = 8
    num_workers: int = 4
    shuffle: bool = True
    use_cache: bool = False


@dataclass
class OptimizerConfig:
    """Optimizer configuration."""
    type: str = "adamw"
    lr: float = 5e-5
    betas: List[float] = field(default_factory=lambda: [0.9, 0.98])
    eps: float = 1e-8
    weight_decay: float = 0.0


@dataclass
class LRSchedulerConfig:
    """Learning rate scheduler configuration."""
    type: str = "cosine_with_warmup"
    warmup_ratio: float = 0.1  # Warmup as fraction of total training steps
    num_training_steps: Optional[int] = None
    min_lr_ratio: float = 0.05


@dataclass
class WandbConfig:
    """Weights & Biases configuration."""
    enabled: bool = True
    project: str = "s2tt-bahnar-custom"
    entity: Optional[str] = None
    run_name: Optional[str] = None


@dataclass
class TensorboardConfig:
    """Tensorboard configuration."""
    enabled: bool = False
    log_dir: str = "./runs"


@dataclass
class TrainingConfig:
    """Training configuration."""
    num_epochs: int = 10
    max_steps: Optional[int] = None
    gradient_accumulation_steps: int = 8
    max_grad_norm: float = 1.0
    
    # Encoder freezing
    freeze_encoder: bool = False
    freeze_encoder_steps: int = 0  # Unfreeze encoder after this many steps (0 = frozen forever)
    
    # torch.compile (PyTorch 2.0+)
    compile: bool = False
    compile_mode: str = "default"  # "default", "reduce-overhead", "max-autotune"
    fullgraph: bool = False
    dynamic: bool = True
    backend: str = "inductor"
    
    # Activation checkpointing (gradient checkpointing)
    activation_checkpointing: bool = False
    
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    lr_scheduler: LRSchedulerConfig = field(default_factory=LRSchedulerConfig)
    
    mixed_precision: Optional[str] = "bf16"
    
    checkpoint_dir: str = "./checkpoints"
    save_every_n_steps: Optional[int] = 400  # Save every N steps (null/0 to disable)
    save_every_n_epochs: Optional[int] = None  # Save every N epochs (null to disable)
    keep_last_n_checkpoints: int = 3
    save_best_n_checkpoints: int = 2
    save_model_only: bool = False  # Only save model weights (smaller files)
    
    validate_every_n_steps: int = 200
    validate_after_n_steps: int = 0
    
    log_every_n_steps: int = 10
    wandb: WandbConfig = field(default_factory=WandbConfig)
    tensorboard: TensorboardConfig = field(default_factory=TensorboardConfig)


@dataclass
class FSDPConfig:
    """FSDP configuration."""
    enabled: bool = False
    sharding_strategy: str = "FULL_SHARD"
    mixed_precision: bool = True
    cpu_offload: bool = False
    backward_prefetch: str = "BACKWARD_PRE"
    forward_prefetch: bool = False
    auto_wrap_policy: str = "transformer_layer"
    min_num_params: float = 1e8


@dataclass
class EvaluationConfig:
    """Evaluation configuration."""
    eval_batch_size: Optional[int] = None  # None = use data.batch_size
    beam_size: int = 5
    max_generation_length: int = None
    length_norm: bool = False
    compression_window: int = 0
    compression_threshold: float = 4.0
    compile: bool = False  # torch.compile for inference (may need BatchLayout patch)
    compile_mode: str = "default"  # default, reduce-overhead, max-autotune


@dataclass
class SystemConfig:
    """System configuration."""
    seed: int = 42


@dataclass
class Config:
    """Full training configuration."""
    model: ModelConfig = field(default_factory=ModelConfig)
    data: DataConfig = field(default_factory=DataConfig)
    training: TrainingConfig = field(default_factory=TrainingConfig)
    fsdp: FSDPConfig = field(default_factory=FSDPConfig)
    evaluation: EvaluationConfig = field(default_factory=EvaluationConfig)
    system: SystemConfig = field(default_factory=SystemConfig)


def load_config(config_path: str) -> Config:
    """Load config from YAML file."""
    import yaml
    from pathlib import Path
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    # Parse nested configs
    model = ModelConfig(**config_dict.get('model', {}))
    data_dict = config_dict.get('data', {})
    columns = ColumnConfig(**data_dict.pop('columns', {}))
    data_dict['columns'] = columns
    data = DataConfig(**data_dict)
    
    training_dict = config_dict.get('training', {})
    optimizer = OptimizerConfig(**training_dict.get('optimizer', {}))
    lr_scheduler = LRSchedulerConfig(**training_dict.get('lr_scheduler', {}))
    wandb = WandbConfig(**training_dict.get('wandb', {}))
    tensorboard = TensorboardConfig(**training_dict.get('tensorboard', {}))
    
    training_dict['optimizer'] = optimizer
    training_dict['lr_scheduler'] = lr_scheduler
    training_dict['wandb'] = wandb
    training_dict['tensorboard'] = tensorboard
    training = TrainingConfig(**training_dict)
    
    fsdp = FSDPConfig(**config_dict.get('fsdp', {}))
    evaluation = EvaluationConfig(**config_dict.get('evaluation', {}))
    system = SystemConfig(**config_dict.get('system', {}))
    
    return Config(
        model=model,
        data=data,
        training=training,
        fsdp=fsdp,
        evaluation=evaluation,
        system=system
    )
