import json
import os
from pathlib import Path
from typing import Any, Tuple

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import TrainerCallback
from trl import SFTConfig


class ForceBatchSizeCallback(TrainerCallback):
    """Force override batch sizes from config."""

    def __init__(self, per_device_batch_size, per_device_eval_batch_size, gradient_accumulation_steps):
        self.per_device_batch_size = per_device_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps

    def on_init_end(self, args, state, control, model=None, trainer=None, **kwargs):
        if trainer is not None:
            trainer.args.per_device_train_batch_size = self.per_device_batch_size
            trainer.args.per_device_eval_batch_size = self.per_device_eval_batch_size
            trainer.args.gradient_accumulation_steps = self.gradient_accumulation_steps
            print("\n   🔧 Force override trong on_init_end:")
            print(f"   - per_device_train_batch_size: {trainer.args.per_device_train_batch_size}")
            print(f"   - per_device_eval_batch_size: {trainer.args.per_device_eval_batch_size}")
            print(f"   - gradient_accumulation_steps: {trainer.args.gradient_accumulation_steps}")

    def on_train_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        if trainer is not None:
            trainer.args.per_device_train_batch_size = self.per_device_batch_size
            trainer.args.per_device_eval_batch_size = self.per_device_eval_batch_size
            trainer.args.gradient_accumulation_steps = self.gradient_accumulation_steps
            print("\n   🔧 Force override trong on_train_begin (sau khi load checkpoint):")
            print(f"   - per_device_train_batch_size: {trainer.args.per_device_train_batch_size}")
            print(f"   - per_device_eval_batch_size: {trainer.args.per_device_eval_batch_size}")
            print(f"   - gradient_accumulation_steps: {trainer.args.gradient_accumulation_steps}")


class DDPStaticGraphCallback(TrainerCallback):
    """Enable static graph for DDP to reduce sync errors."""

    def on_step_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        if state.global_step != 0:
            return
        if not torch.distributed.is_initialized():
            return

        ddp_model = None
        if trainer is not None and hasattr(trainer, "model"):
            model_obj = trainer.model
            if isinstance(model_obj, DDP):
                ddp_model = model_obj
            elif hasattr(trainer, "accelerator") and trainer.accelerator is not None:
                accel = trainer.accelerator
                if hasattr(accel, "_models") and accel._models:
                    if isinstance(accel._models, dict):
                        model_candidates = accel._models.values()
                    else:
                        model_candidates = accel._models
                    for m in model_candidates:
                        if isinstance(m, DDP):
                            ddp_model = m
                            break
                if ddp_model is None and hasattr(accel, "model") and isinstance(accel.model, DDP):
                    ddp_model = accel.model
        if ddp_model is None and isinstance(model, DDP):
            ddp_model = model

        if ddp_model is not None:
            try:
                ddp_model._set_static_graph()
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                if rank == 0:
                    print("   ✅ Enabled static graph for DDP")
            except Exception as e:
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                if rank == 0:
                    print(f"   ⚠️ Could not set static graph on DDP: {e}")
            return

        if trainer is not None and hasattr(trainer, "model"):
            try:
                for name, module in trainer.model.named_modules():
                    if isinstance(module, DDP):
                        module._set_static_graph()
                        rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                        if rank == 0:
                            print(f"   ✅ Enabled static graph for DDP (found at {name})")
                        return
            except Exception as e:
                rank = torch.distributed.get_rank() if torch.distributed.is_initialized() else 0
                if rank == 0:
                    print(f"   ⚠️ Could not find DDP model to set static graph: {e}")


def load_env_file():
    env_path = Path(".env")
    if not env_path.exists():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def login_wandb():
    try:
        import wandb
    except Exception as exc:
        print(f"⚠️ wandb chưa cài, bỏ qua login ({exc})")
        return

    api_key = os.environ.get("WANDB_API_KEY")
    if not api_key:
        print("⚠️ Không tìm thấy WANDB_API_KEY trong env/.env, bỏ qua login")
        return
    try:
        wandb.login(key=api_key)
        print("✅ Đã login W&B từ WANDB_API_KEY")
    except Exception as exc:
        print(f"⚠️ W&B login thất bại: {exc}")


def load_json_config(config_path: str, setup_cache_env: bool = False):
    config_file = Path(config_path)
    if not config_file.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    print(f"✅ Đã load config từ {config_path}")

    if setup_cache_env:
        cache_dir = config.get("cache_dir")
        if cache_dir:
            cache_path = (Path(config_path).parent / cache_dir).resolve()
            cache_path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cache_path))
            os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_path))
            os.environ.setdefault("HF_DATASETS_CACHE", str(cache_path / "datasets"))
            print(f"📁 Model cache dir: {cache_path}")
    return config


def get_torch_dtype(config) -> torch.dtype:
    dtype_str = config["model"].get("dtype", "float32")
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    return dtype_map.get(dtype_str, torch.float32)


def load_unsloth_lora_student(config: dict) -> Tuple[Any, Any]:
    """
    Load base model + LoRA từ config (SFT student, không quant 4/8 bit).
    Cache: HF_HOME (thường được load_json_config set từ config.cache_dir).
    """
    from unsloth import FastLanguageModel

    model_config = config["model"]
    lora_config = config["lora"]
    model_name = model_config["model_name"]
    max_seq_length = model_config["max_seq_length"]
    dtype = get_torch_dtype(config)
    cache_dir = os.environ.get("HF_HOME") or None

    print(f"\n{'='*70}")
    print(f"📦 ĐANG LOAD MODEL")
    print("="*70)
    print(f"   Model: {model_name}")
    print(f"   Max sequence length: {max_seq_length}")
    print(f"   Dtype: {dtype}")
    if cache_dir:
        print(f"   Cache dir: {cache_dir}")

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        device_map=None,
        load_in_4bit=False,
        load_in_8bit=False,
        cache_dir=cache_dir,
    )

    print("\n   Cấu hình LoRA adapters...")
    print(f"   - LoRA r: {lora_config['lora_r']}")
    print(f"   - LoRA alpha: {lora_config['lora_alpha']}")
    print(f"   - LoRA dropout: {lora_config['lora_dropout']}")

    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_config["lora_r"],
        target_modules=lora_config["target_modules"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
        use_gradient_checkpointing=lora_config["use_gradient_checkpointing"],
        random_state=lora_config["random_state"],
        use_rslora=lora_config["use_rslora"],
        loftq_config=lora_config.get("loftq_config") or {},
    )

    if lora_config.get("train_full_embed_tokens", False):
        try:
            embed = model.get_input_embeddings()
            if embed is not None and hasattr(embed, "weight"):
                embed.weight.requires_grad_(True)
                print("   ✅ Đã bật train full cho embed_tokens (toàn bộ embedding matrix).")
        except Exception as e:
            print(f"   ⚠️ Không thể bật train full cho embed_tokens: {e}")

    print("   ✅ Model đã sẵn sàng!")
    print("   ℹ️  Model sẽ được compile bởi SFTConfig nếu torch_compile=True")
    return model, tokenizer


def load_unsloth_lora_from_checkpoint(config: dict, checkpoint_path) -> Tuple[Any, Any]:
    """
    Load student từ thư mục checkpoint (adapter + base), rồi FastLanguageModel.for_training().
    """
    from unsloth import FastLanguageModel

    model_config = config["model"]
    max_seq_length = model_config["max_seq_length"]
    dtype = get_torch_dtype(config)

    checkpoint_path = Path(checkpoint_path)
    print(f"\n{'='*70}")
    print(f"📦 ĐANG LOAD MODEL TỪ CHECKPOINT (Native Unsloth)")
    print("="*70)
    print(f"   Checkpoint: {checkpoint_path}")
    print(f"   Max sequence length: {max_seq_length}")
    print(f"   Dtype: {dtype}")

    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    cache_dir = os.environ.get("HF_HOME") or None
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=str(checkpoint_path),
        max_seq_length=max_seq_length,
        dtype=dtype,
        device_map=None,
        load_in_4bit=False,
        load_in_8bit=False,
        cache_dir=cache_dir,
    )

    print("   ⚙️  Switching to training mode via FastLanguageModel.for_training()...")
    FastLanguageModel.for_training(model)

    trainable_params, all_param = model.get_nb_trainable_parameters()
    print(
        f"   📊 Trainable params: {trainable_params:,d} || All params: {all_param:,d} "
        f"|| Trainable%: {100 * trainable_params / all_param:.4f}%"
    )
    print("   ✅ Model đã load từ checkpoint và sẵn sàng train!")
    return model, tokenizer


def get_cache_dir(config):
    cache_dir = config.get("cache_dir")
    if not cache_dir:
        cache_dir = config.get("model", {}).get("cache_dir")
    return str(cache_dir) if cache_dir else None

# transformers enable_tf32() dùng legacy allow_tf32; torch.compile/inductor cần API TF32 mới → tránh mix.
_TRANSFORMERS_TF32_PATCH_FOR_INDUCTOR = False
def _maybe_patch_transformers_tf32_for_inductor(training_config: dict) -> None:
    global _TRANSFORMERS_TF32_PATCH_FOR_INDUCTOR
    if _TRANSFORMERS_TF32_PATCH_FOR_INDUCTOR:
        return
    if not training_config.get("torch_compile", False):
        return
    if not torch.cuda.is_available():
        return
    if not hasattr(torch, "set_float32_matmul_precision"):
        return
    import transformers.training_args as ta
    import transformers.utils.import_utils as iu
    def enable_tf32_new(enable: bool) -> None:
        torch.set_float32_matmul_precision("high" if enable else "highest")
    ta.enable_tf32 = enable_tf32_new
    iu.enable_tf32 = enable_tf32_new
    _TRANSFORMERS_TF32_PATCH_FOR_INDUCTOR = True
    print(
        "   ℹ️  TF32: dùng torch.set_float32_matmul_precision (tương thích torch.compile/inductor; "
        "tránh mix legacy allow_tf32)."
    )


def apply_teacher_torch_compile_if_configured(model, kd_config: dict):
    """
    Teacher là module riêng; TrainingArguments/SFTConfig.torch_compile chỉ áp dụng cho model học sinh.
    Bật bằng knowledge_distillation.teacher_torch_compile.

    Tham số torch.compile đọc từ knowledge_distillation.teacher_torch_compile_options (dict).
    JSON null → bỏ qua key đó (dùng mặc định PyTorch). Tương thích cũ: teacher_torch_compile_mode ở top-level.
    """
    if not kd_config.get("teacher_torch_compile", False):
        return model
    if kd_config.get("load_in_4bit") or kd_config.get("load_in_8bit"):
        print(
            "   ⚠️ teacher_torch_compile: bỏ qua khi load_in_4bit/load_in_8bit "
            "(torch.compile với quant thường không ổn định)."
        )
        return model
    try:
        opts = kd_config.get("teacher_torch_compile_options")
        if not isinstance(opts, dict):
            opts = {}
        # Tương thích: mode chỉ ở top-level
        if "mode" not in opts and kd_config.get("teacher_torch_compile_mode"):
            opts = {**opts, "mode": kd_config["teacher_torch_compile_mode"]}
        if not opts:
            opts = {"mode": "default"}

        allowed = ("mode", "fullgraph", "dynamic", "backend")
        compile_kwargs = {k: opts[k] for k in allowed if k in opts and opts[k] is not None}

        compiled = torch.compile(model, **compile_kwargs)
        print(f"   ✅ torch.compile(teacher) kwargs={compile_kwargs}")
        return compiled
    except Exception as e:
        print(f"   ⚠️ torch.compile(teacher) thất bại, dùng eager: {e}")
        return model


def create_training_args(config, tokenizer) -> SFTConfig:
    model_config = config["model"]
    training_config = config["training"]
    _maybe_patch_transformers_tf32_for_inductor(training_config)
    per_device_batch = training_config.get("batch_size", training_config.get("per_gpu_batch_size"))
    if per_device_batch is None:
        raise ValueError("Config missing 'batch_size' or 'per_gpu_batch_size'")

    per_device_eval_batch = training_config.get("per_device_eval_batch_size", per_device_batch)
    gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 1)

    tf32 = training_config.get("tf32", False)

    print("\n   📊 Training Config Values:")
    print(f"   - per_device_train_batch_size: {per_device_batch}")
    print(f"   - per_device_eval_batch_size: {per_device_eval_batch}")
    print(f"   - gradient_accumulation_steps: {gradient_accumulation_steps}")
    print(f"   - tf32: {tf32}")

    eos_token = getattr(tokenizer, "eos_token", None)
    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    print(f"eos_token: {eos_token}")
    if eos_token is None:
        raise ValueError("Tokenizer is missing eos_token; cannot build SFTConfig")
    if eos_token_id is None:
        raise ValueError("Tokenizer is missing eos_token_id; cannot build SFTConfig")

    return SFTConfig(
        output_dir=training_config["output_dir"],
        num_train_epochs=training_config["num_train_epochs"],
        per_device_train_batch_size=per_device_batch,
        per_device_eval_batch_size=per_device_eval_batch,
        gradient_accumulation_steps=gradient_accumulation_steps,
        warmup_ratio=training_config["warmup_ratio"],
        learning_rate=training_config["learning_rate"],
        auto_find_batch_size=False,
        bf16=training_config["bf16"],
        tf32=tf32,
        logging_steps=training_config["logging_steps"],
        eval_strategy=training_config["eval_strategy"],
        eval_steps=training_config["eval_steps"],
        save_strategy=training_config["save_strategy"],
        save_steps=training_config["save_steps"],
        save_total_limit=training_config["save_total_limit"],
        dataloader_num_workers=training_config["dataloader_num_workers"],
        dataloader_prefetch_factor=training_config["dataloader_prefetch_factor"],
        optim=training_config["optim"],
        weight_decay=training_config["weight_decay"],
        lr_scheduler_type=training_config["lr_scheduler_type"],
        seed=training_config["seed"],
        report_to=training_config["report_to"],
        run_name=training_config["run_name"],
        max_length=model_config["max_seq_length"],
        packing=training_config["packing"],
        remove_unused_columns=training_config["remove_unused_columns"],
        eos_token="<|im_end|>",
        torch_compile=training_config["torch_compile"],
        ddp_find_unused_parameters=False,
    )


def print_training_info(config, train_dataset, eval_dataset):
    training_config = config["training"]
    per_device_batch = training_config.get("batch_size", training_config.get("per_gpu_batch_size"))
    world_size = 1
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        world_size = torch.distributed.get_world_size()

    print(f"\n{'='*70}")
    print("📊 THÔNG TIN HUẤN LUYỆN")
    print("=" * 70)
    print(f"   Train samples: {len(train_dataset)}")
    print(f"   Val samples: {len(eval_dataset)}")
    print(f"   Epochs: {training_config['num_train_epochs']}")
    print(f"   Batch size (per device): {per_device_batch}")
    print(f"   Gradient accumulation: {training_config['gradient_accumulation_steps']}")
    print(f"   World size (num processes): {world_size}")
    print(
        f"   Effective batch size: "
        f"{per_device_batch * training_config['gradient_accumulation_steps'] * world_size}"
    )
    print(f"   Learning rate: {training_config['learning_rate']}")
    print(f"   Warmup ratio: {training_config['warmup_ratio']}")
    print(f"   Output dir: {training_config['output_dir']}")
