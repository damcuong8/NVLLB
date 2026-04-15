import json
import os

# Unsloth phải import sớm để patch transformers/trl đúng cách
import unsloth

from pathlib import Path
from typing import Dict

import torch

from dataset import BidirectionalDataset, QwenChatCollator
from dataloader import DynamicSFTTrainer
from trl import SFTTrainer, SFTConfig
from train_callback import MTMetricsCallback
from train_utils import (
    ForceBatchSizeCallback as SharedForceBatchSizeCallback,
    DDPStaticGraphCallback as SharedDDPStaticGraphCallback,
    load_env_file,
    login_wandb,
    load_json_config,
    create_training_args,
    print_training_info,
    load_unsloth_lora_student,
    load_unsloth_lora_from_checkpoint,
)


class UnslothBahnarVietMTTrainer:
    """Trainer cho Medical MT sử dụng Unsloth và LoRA"""

    def __init__(self, config_path: str = "config.json"):
        """
        Khởi tạo trainer từ file config
        
        Args:
            config_path: Đường dẫn đến file config.json
        """
        self._load_env()  # nạp biến môi trường từ .env (nếu có)
        self.config = self._load_config(config_path)
        self.model = None
        self.tokenizer = None

    def _load_env(self):
        """Load biến môi trường từ file .env nếu có."""
        load_env_file()

    def _login_wandb(self):
        """Đăng nhập Weights & Biases từ biến môi trường WANDB_API_KEY."""
        login_wandb()

    def _load_config(self, config_path: str) -> Dict:
        """Load cấu hình từ file JSON"""
        return load_json_config(config_path, setup_cache_env=True)

    def _resolve_text_tokenizer(self, tokenizer_like):
        """
        Unsloth có thể trả về processor (vd: Qwen3VLProcessor) thay vì tokenizer thuần.
        Dataset/collator hiện dùng API text tokenizer (.encode/.pad/.eos_token),
        nên unwrap về tokenizer con khi cần.
        """
        if hasattr(tokenizer_like, "encode") and hasattr(tokenizer_like, "pad"):
            return tokenizer_like

        nested_tokenizer = getattr(tokenizer_like, "tokenizer", None)
        if nested_tokenizer is not None and hasattr(nested_tokenizer, "encode") and hasattr(nested_tokenizer, "pad"):
            print("   ℹ️  Received processor; using nested text tokenizer for training.")
            return nested_tokenizer

        raise TypeError(
            f"Unsupported tokenizer object type: {type(tokenizer_like).__name__}. "
            "Expected tokenizer with encode/pad or processor.tokenizer."
        )

    def load_model(self):
        """Load model với Unsloth và cấu hình LoRA từ config"""
        self.model, tokenizer_like = load_unsloth_lora_student(self.config)
        self.tokenizer = self._resolve_text_tokenizer(tokenizer_like)
        return self.model, self.tokenizer

    def _load_model_from_checkpoint(self, checkpoint_path: str):
        """
        Load model từ checkpoint để resume training
        
        Args:
            checkpoint_path: Đường dẫn đến checkpoint
        """
        self.model, tokenizer_like = load_unsloth_lora_from_checkpoint(
            self.config, checkpoint_path
        )
        self.tokenizer = self._resolve_text_tokenizer(tokenizer_like)
        return self.model, self.tokenizer

    def _create_training_args(self) -> SFTConfig:
        """Tạo training arguments từ config"""
        return create_training_args(self.config, self.tokenizer)

    def _print_training_info(self, train_dataset, eval_dataset):
        """In thông tin huấn luyện"""
        print_training_info(self.config, train_dataset, eval_dataset)

    def train(self, resume_from_checkpoint=None, load_weights_from_checkpoint=None):
        """
        Huấn luyện model sử dụng cấu hình từ config
        
        Args:
            resume_from_checkpoint: Đường dẫn đến checkpoint để resume training (cả weights + trainer state).
            load_weights_from_checkpoint: Chỉ load weights từ checkpoint, train từ đầu (1 epoch trên subset, v.v.).
                                         Không load trainer_state.json — dùng khi muốn "thêm 1 epoch" trên subset.
        """
        # Đăng nhập W&B nếu có key
        self._login_wandb()

        # Load model: từ checkpoint (chỉ weights) hoặc từ base
        if load_weights_from_checkpoint:
            self._load_model_from_checkpoint(load_weights_from_checkpoint)
        else:
            self.load_model()
        
        # Load datasets (KD: dùng train_kd.py)
        data_config = self.config["data"]
        max_seq_length = self.config["model"]["max_seq_length"]

        max_train_samples = data_config.get("max_train_samples")  # None = full data; int = subset
        if max_train_samples is not None:
            print(f"\n   📌 Chỉ dùng subset: max_train_samples = {max_train_samples}")
        train_dataset = BidirectionalDataset(
            data_config.get("train_csv_paths"),
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=None,
            direction="ba2vi",
            max_seq_length=max_seq_length,
            max_lines=max_train_samples,
            kd_enabled=False,
        )
        eval_dataset = BidirectionalDataset(
            data_config["val_csv_path"],
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=None,
            direction="ba2vi",
            max_seq_length=max_seq_length,
            kd_enabled=False,
        )

        data_collator = QwenChatCollator(
            self.tokenizer,
            max_seq_length=max_seq_length,
            kd_enabled=False,
        )
        
        # Print training info
        self._print_training_info(train_dataset, eval_dataset)
        
        # Create training arguments
        training_args = self._create_training_args()
        # Ép set EOS để tránh TRL dùng "<EOS_TOKEN>"
        training_args.eos_token = self.tokenizer.eos_token

        # (TẠM THỜI TẮT) Callback BLEU/chrF++ trong lúc train vì Unsloth + generate đang gây lỗi.
        training_config = self.config["training"]
        # metrics_callback = MTMetricsCallback(...)
        
        # Lấy giá trị batch size từ config để dùng trong callback
        training_config = self.config["training"]
        per_device_batch = training_config.get("batch_size", training_config.get("per_gpu_batch_size"))
        per_device_eval_batch = training_config.get("per_device_eval_batch_size", per_device_batch)
        gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 1)
        
        # Create trainer với các callback kỹ thuật, KHÔNG gắn metrics_callback
        callbacks = []
        # Thêm callback để force override batch size (chạy trong on_train_begin)
        callbacks.append(SharedForceBatchSizeCallback(
            per_device_batch_size=per_device_batch,
            per_device_eval_batch_size=per_device_eval_batch,
            gradient_accumulation_steps=gradient_accumulation_steps
        ))
        if torch.distributed.is_initialized() or (torch.distributed.is_available() and torch.cuda.device_count() > 1):
            callbacks.append(SharedDDPStaticGraphCallback())
        
        use_dynamic_batching = training_config.get("use_dynamic_batching", True)
        trainer_cls = DynamicSFTTrainer if use_dynamic_batching else SFTTrainer
        trainer_kwargs = {}
        if use_dynamic_batching:
            trainer_kwargs = {
                "max_tokens_per_batch": training_config.get("max_tokens_per_batch", 20480),
                "mode": training_config.get("batch_mode", "random"),
                "batch_size_multiple": training_config.get("batch_size_multiple", 8),
                "dataloader_num_workers": training_config.get("dataloader_num_workers", 8),
                "dataloader_prefetch_factor": training_config.get("dataloader_prefetch_factor", 4),
                "dataloader_pin_memory": training_config.get("dataloader_pin_memory", True),
            }
            print(
                "   📦 Dynamic batching enabled: "
                f"mode={trainer_kwargs['mode']}, "
                f"max_tokens_per_batch={trainer_kwargs['max_tokens_per_batch']}, "
                f"batch_size_multiple={trainer_kwargs['batch_size_multiple']}"
            )
        else:
            print("   📦 Dynamic batching disabled: using standard fixed batch sampler.")

        trainer = trainer_cls(
            model=self.model,
            processing_class=self.tokenizer,
            train_dataset=train_dataset,
            data_collator=data_collator,
            eval_dataset=eval_dataset,
            args=training_args,
            callbacks=callbacks,
            **trainer_kwargs
        )
        
        # Debug: In ra giá trị thực tế từ training_args sau khi tạo trainer
        print(f"\n   🔍 Training Args sau khi tạo trainer:")
        print(f"   - per_device_train_batch_size: {training_args.per_device_train_batch_size}")
        print(f"   - per_device_eval_batch_size: {training_args.per_device_eval_batch_size}")
        print(f"   - gradient_accumulation_steps: {training_args.gradient_accumulation_steps}")

        # Start training
        print(f"\n{'='*70}")
        if load_weights_from_checkpoint:
            print(f"🔄 LOAD WEIGHTS TỪ CHECKPOINT (train từ đầu, không resume state): {load_weights_from_checkpoint}")
            print("="*70)
            trainer.train(resume_from_checkpoint=False)
        elif resume_from_checkpoint:
            print(f"🔄 TIẾP TỤC HUẤN LUYỆN TỪ CHECKPOINT: {resume_from_checkpoint}")
            print("="*70)
            
            # Unsloth + TRL đôi khi gặp vấn đề khi load model.safetensors.index.json
            # Hack: Đảm bảo checkpoint path là string tuyệt đối
            checkpoint_path = Path(resume_from_checkpoint).absolute()
            
            # Khi resume từ checkpoint, Unsloth/Transformers sẽ load training args từ checkpoint
            # và có thể override các giá trị mới. 
            # Theo GitHub issue #973 của Unsloth, vấn đề là trainer_state.json ghi đè các giá trị mới.
            # Giải pháp: Cập nhật trainer_state.json với giá trị mới thay vì xóa (vì Transformers cần nó để resume)
            trainer_state_file = checkpoint_path / "trainer_state.json"
            if trainer_state_file.exists():
                print(f"\n   ⚠️  Cập nhật trainer_state.json với batch size mới (theo Unsloth issue #973):")
                print(f"   - File: {trainer_state_file}")
                try:
                    import json
                    # Đọc trainer_state.json hiện tại
                    with open(trainer_state_file, 'r', encoding='utf-8') as f:
                        trainer_state = json.load(f)
                    
                    # Cập nhật các giá trị batch size
                    training_config = self.config["training"]
                    per_device_batch = training_config.get("batch_size", training_config.get("per_gpu_batch_size"))
                    gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 1)
                    
                    # Cập nhật train_batch_size và gradient_accumulation_steps trong trainer_state
                    if "train_batch_size" in trainer_state:
                        old_train_batch_size = trainer_state["train_batch_size"]
                        trainer_state["train_batch_size"] = per_device_batch
                        print(f"   - train_batch_size: {old_train_batch_size} -> {trainer_state['train_batch_size']}")
                    
                    if "per_device_train_batch_size" in trainer_state:
                        old_per_device = trainer_state["per_device_train_batch_size"]
                        trainer_state["per_device_train_batch_size"] = per_device_batch
                        print(f"   - per_device_train_batch_size: {old_per_device} -> {per_device_batch}")
                    
                    if "gradient_accumulation_steps" in trainer_state:
                        old_ga = trainer_state["gradient_accumulation_steps"]
                        trainer_state["gradient_accumulation_steps"] = gradient_accumulation_steps
                        print(f"   - gradient_accumulation_steps: {old_ga} -> {gradient_accumulation_steps}")
                    
                    # Lưu lại file
                    with open(trainer_state_file, 'w', encoding='utf-8') as f:
                        json.dump(trainer_state, f, indent=2, ensure_ascii=False)
                    print(f"   ✅ Đã cập nhật trainer_state.json")
                except Exception as e:
                    print(f"   ⚠️  Không thể cập nhật trainer_state.json: {e}")
                    print(f"   ⚠️  Sẽ dùng callback để override sau khi trainer được khởi tạo")
            
            # Callback ForceBatchSizeCallback sẽ force override lại 
            # trong on_init_end và on_train_begin (sau khi checkpoint được load)
            
            trainer.train(resume_from_checkpoint=str(checkpoint_path))
        else:
            print(f"🚀 BẮT ĐẦU HUẤN LUYỆN MỚI")
            print("="*70)
            trainer.train()

        # Save model
        output_dir = self.config["training"]["output_dir"]
        print(f"\n{'='*70}")
        print(f"💾 ĐANG LƯU MODEL")
        print("="*70)
        print(f"   Output directory: {output_dir}")
        trainer.save_model(output_dir)
        self.tokenizer.save_pretrained(output_dir)

        print("\n✅ Huấn luyện hoàn tất!")
        return trainer

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Train BahnarViet MT model với Unsloth")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config.json",
        help="Đường dẫn đến file config.json"
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Đường dẫn đến checkpoint để resume training (cả weights + trainer state)"
    )
    parser.add_argument(
        "--continue-weights-only",
        type=str,
        nargs="?",
        const="bahnar_viet_t2t/checkpoint-6430",
        default=None,
        help="Chỉ load weights từ checkpoint rồi train từ đầu. Không truyền path thì dùng bahnar_viet_t2t/checkpoint-6430. VD: --continue-weights-only hoặc --continue-weights-only path/to/checkpoint"
    )
    
    args = parser.parse_args()

    import os
    os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    # Set expandable segments to reduce memory fragmentation
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    
    # Khởi tạo trainer từ config.json
    trainer = UnslothBahnarVietMTTrainer(config_path=args.config)

    # Xác định chế độ resume: CLI args ưu tiên hơn config
    resume_cfg = trainer.config.get("resume", {})
    resume_enabled = resume_cfg.get("enabled", False)
    resume_mode = resume_cfg.get("mode", "resume")        # "resume" | "weights_only"
    resume_ckpt_cfg = resume_cfg.get("checkpoint_path")   # path hoặc null

    if args.continue_weights_only:
        # CLI --continue-weights-only được ưu tiên
        trainer.train(resume_from_checkpoint=None, load_weights_from_checkpoint=args.continue_weights_only)
    elif args.resume_from_checkpoint:
        # CLI --resume-from-checkpoint được ưu tiên
        trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    elif resume_enabled and resume_ckpt_cfg:
        # Đọc từ config.resume
        print(f"\n   ℹ️  Chế độ resume từ config: mode='{resume_mode}', checkpoint='{resume_ckpt_cfg}'")
        if resume_mode == "weights_only":
            trainer.train(resume_from_checkpoint=None, load_weights_from_checkpoint=resume_ckpt_cfg)
        else:
            trainer.train(resume_from_checkpoint=resume_ckpt_cfg)
    else:
        trainer.train()