import json
import os
from collections import Counter

# Env cho Unsloth
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
#os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"

# Unsloth phải import sớm để patch transformers/trl đúng cách
import unsloth
from unsloth import FastLanguageModel

from pathlib import Path
from typing import Dict

import torch

# -----------------------------------------------------------------------------
# PATCH: Ghi đè move_to_device của Unsloth để tránh lỗi "Invalid target device: None"
try:
    from unsloth.models import llama as unsloth_llama

    def patched_move_to_device(target_device, *tensors):
        """
        Bản vá cho unsloth.models._utils.move_to_device.
        Nếu target_device=None (bug hiện tại), ta fallback sang device của tensor đầu tiên
        hoặc 'cuda:0' / 'cpu' nếu không có.
        """
        if target_device is None:
            if tensors and hasattr(tensors[0], "device"):
                target_device = tensors[0].device
            else:
                target_device = torch.device(
                    "cuda:0" if torch.cuda.is_available() else "cpu"
                )

        if isinstance(target_device, int):
            target_device = torch.device(target_device)
        elif isinstance(target_device, str):
            target_device = torch.device(target_device)
        elif isinstance(target_device, torch.device):
            pass
        else:
            raise ValueError(f"Invalid target device: {target_device}")

        moved = []
        for t in tensors:
            # Chỉ move nếu là tensor có .device
            if hasattr(t, "device") and t.device != target_device:
                moved.append(t.to(target_device))
            else:
                moved.append(t)
        return tuple(moved) if len(moved) > 1 else moved[0]

    # Ghi đè hàm trong module llama (LlamaModel_fast_forward_inference_custom dùng hàm này)
    unsloth_llama.move_to_device = patched_move_to_device
    print("✅ Patched unsloth.models.llama.move_to_device to handle None target_device")
except Exception as _e:
    print("⚠️ Không thể patch unsloth move_to_device:", _e)
# -----------------------------------------------------------------------------

from torch.nn.parallel import DistributedDataParallel as DDP
from dataset import BidirectionalDataset, QwenChatCollator
from dataloader import DynamicSFTTrainer
from trl import SFTTrainer, SFTConfig
from transformers import TrainerCallback
import torch.nn.functional as F
from train_callback import MTMetricsCallback
from collections import Counter


def get_top_bahnar_token_ids(tokenizer, texts, min_freq=10, top_k=None):
    """
    texts: iterable of bahnar strings
    min_freq: minimal count threshold to include token
    top_k: optional, keep top_k most frequent tokens
    returns: list of token ids
    """
    counter = Counter()
    for txt in texts:
        toks = tokenizer.encode(txt, add_special_tokens=False)
        counter.update(toks)
    # filter by min_freq
    items = [(tok_id, freq) for tok_id, freq in counter.items() if freq >= min_freq]
    items.sort(key=lambda x: x[1], reverse=True)
    if top_k:
        items = items[:top_k]
    ids = [tok_id for tok_id, _ in items]
    return ids


class ForceBatchSizeCallback(TrainerCallback):
    """Callback to force override batch size and gradient accumulation steps from config"""
    
    def __init__(self, per_device_batch_size, per_device_eval_batch_size, gradient_accumulation_steps):
        self.per_device_batch_size = per_device_batch_size
        self.per_device_eval_batch_size = per_device_eval_batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
    
    def on_init_end(self, args, state, control, model=None, trainer=None, **kwargs):
        """Force override batch size values right after trainer initialization"""
        if trainer is not None:
            trainer.args.per_device_train_batch_size = self.per_device_batch_size
            trainer.args.per_device_eval_batch_size = self.per_device_eval_batch_size
            trainer.args.gradient_accumulation_steps = self.gradient_accumulation_steps
            print(f"\n   🔧 Force override trong on_init_end:")
            print(f"   - per_device_train_batch_size: {trainer.args.per_device_train_batch_size}")
            print(f"   - per_device_eval_batch_size: {trainer.args.per_device_eval_batch_size}")
            print(f"   - gradient_accumulation_steps: {trainer.args.gradient_accumulation_steps}")
    
    def on_train_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        """Force override batch size values again at the start of training (after checkpoint load)"""
        if trainer is not None:
            trainer.args.per_device_train_batch_size = self.per_device_batch_size
            trainer.args.per_device_eval_batch_size = self.per_device_eval_batch_size
            trainer.args.gradient_accumulation_steps = self.gradient_accumulation_steps
            print(f"\n   🔧 Force override trong on_train_begin (sau khi load checkpoint):")
            print(f"   - per_device_train_batch_size: {trainer.args.per_device_train_batch_size}")
            print(f"   - per_device_eval_batch_size: {trainer.args.per_device_eval_batch_size}")
            print(f"   - gradient_accumulation_steps: {trainer.args.gradient_accumulation_steps}")


class UnslothReturnLogitsCallback(TrainerCallback):
    """
    Giữ UNSLOTH_RETURN_LOGITS="1" trong suốt training (theo GitHub unslothai/unsloth#3071).
    Unsloth có thể ghi đè env này khi train bắt đầu; callback này set lại trước train và mỗi step.
    """
    def on_train_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

    def on_step_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"


class DDPStaticGraphCallback(TrainerCallback):
    """Callback to enable static graph for DDP to avoid 'marked as ready twice' error"""
    
    def on_step_begin(self, args, state, control, model=None, trainer=None, **kwargs):
        """Set static graph on DDP model at first step (when model is definitely wrapped)"""
        # Only run on first step
        if state.global_step != 0:
            return
        
        if not torch.distributed.is_initialized():
            return
        
        # Find DDP-wrapped model - try multiple approaches
        ddp_model = None
        
        # Method 1: Check trainer's model (most reliable)
        if trainer is not None:
            if hasattr(trainer, 'model'):
                model_obj = trainer.model
                if isinstance(model_obj, DDP):
                    ddp_model = model_obj
                # Sometimes model is wrapped in accelerator
                elif hasattr(trainer, 'accelerator') and trainer.accelerator is not None:
                    accel = trainer.accelerator
                    # Try accelerator._models (list)
                    if hasattr(accel, '_models') and accel._models:
                        for m in accel._models:
                            if isinstance(m, DDP):
                                ddp_model = m
                                break
                    # Try accelerator.model
                    if ddp_model is None and hasattr(accel, 'model'):
                        if isinstance(accel.model, DDP):
                            ddp_model = accel.model
                    # Try accelerator._models (dict)
                    if ddp_model is None and hasattr(accel, '_models') and isinstance(accel._models, dict):
                        for m in accel._models.values():
                            if isinstance(m, DDP):
                                ddp_model = m
                                break
        
        # Method 2: Check the model parameter directly
        if ddp_model is None and model is not None:
            if isinstance(model, DDP):
                ddp_model = model
        
        # Set static graph if found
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
        else:
            # Try to find and set on all modules recursively as last resort
            if trainer is not None and hasattr(trainer, 'model'):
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


class KDSFTTrainer(SFTTrainer):
    """
    Custom SFTTrainer with Knowledge Distillation support.
    Computes loss as: TaskLoss + alpha * KDLoss
    """
    def __init__(self, teacher_model=None, kd_alpha=0.5, kd_temperature=2.0, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.teacher_model = teacher_model
        self.kd_alpha = kd_alpha
        self.kd_temperature = kd_temperature
        
        if self.teacher_model:
            self.teacher_model.eval()
            print(f"   🎓 KD Enabled: alpha={kd_alpha}, temperature={kd_temperature}")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        # If no teacher, fallback to standard SFT loss
        if self.teacher_model is None:
            return super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)

        # Tách các field text/teacher ra khỏi inputs
        teacher_input_ids = inputs.pop("teacher_input_ids", None)
        teacher_attention_mask = inputs.pop("teacher_attention_mask", None)
        _ = inputs.pop("teacher_text", None)
        _ = inputs.pop("src_text", None)
        _ = inputs.pop("tgt_text", None)

        # KD từ token ngay sau </think> (id 151668) trở đi — prompt student/teacher khác độ dài nên căn theo end think
        END_THINK_TOKEN_ID = 151668  # </think>
        student_input_ids = inputs["input_ids"]
        student_attention_mask = inputs.get("attention_mask")
        if student_attention_mask is None:
            student_attention_mask = torch.ones_like(student_input_ids, dtype=torch.long, device=student_input_ids.device)
        B, Ls = student_input_ids.shape
        device = student_input_ids.device
        match_s = (student_input_ids == END_THINK_TOKEN_ID) & (student_attention_mask == 1)
        arange_s = torch.arange(Ls, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        student_end_think_pos = torch.where(match_s, arange_s, Ls).min(dim=1)[0]

        if teacher_input_ids is not None:
            teacher_input_ids = teacher_input_ids.to(device)
            Lt = teacher_input_ids.size(1)
            teacher_attn = teacher_attention_mask.to(device) if teacher_attention_mask is not None else torch.ones_like(teacher_input_ids, device=device)
            match_t = (teacher_input_ids == END_THINK_TOKEN_ID) & (teacher_attn == 1)
            arange_t = torch.arange(Lt, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
            teacher_end_think_pos = torch.where(match_t, arange_t, Lt).min(dim=1)[0]
        else:
            teacher_end_think_pos = torch.zeros(B, device=device, dtype=torch.long)
            Lt = 0

        # 1. Forward TEACHER trước (no_grad, không giữ activation) để giảm peak memory
        with torch.no_grad():
            if teacher_input_ids is not None:
                t_device = next(self.teacher_model.parameters()).device
                teacher_kwargs = {
                    "input_ids": teacher_input_ids.to(t_device),
                }
                if teacher_attention_mask is not None:
                    teacher_kwargs["attention_mask"] = teacher_attention_mask.to(t_device)
                teacher_outputs = self.teacher_model(**teacher_kwargs)
            else:
                teacher_outputs = self.teacher_model(**inputs)

        # 2. Forward STUDENT (có grad, giữ activation cho backward)
        outputs = model(**inputs)
        task_loss = outputs.loss if outputs.loss is not None else 0

        # 3. KD từ token ngay sau </think> trở đi; student/teacher căn theo min length
        student_logits = outputs.logits
        teacher_logits = teacher_outputs.logits
        labels = inputs["labels"]
        shift_labels = labels[..., 1:].contiguous()
        shift_student_logits = student_logits[..., :-1, :].contiguous()
        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()

        kd_losses = []
        for i in range(B):
            # shift_logits[pos] dự đoán token tại pos+1 → bắt đầu từ vị trí </think>
            start_s = student_end_think_pos[i].item()
            start_t = teacher_end_think_pos[i].item() if teacher_input_ids is not None else 0
            len_s = shift_student_logits.size(1) - start_s
            len_t = shift_teacher_logits.size(1) - start_t if teacher_input_ids is not None else 0
            if teacher_input_ids is None or len_t <= 0:
                continue
            num_kd = min(len_s, len_t)
            if num_kd <= 0:
                continue
            if student_end_think_pos[i].item() >= Ls or teacher_end_think_pos[i].item() >= Lt:
                continue
            s_slice = shift_student_logits[i, start_s : start_s + num_kd, :]
            t_slice = shift_teacher_logits[i, start_t : start_t + num_kd, :]
            lab_slice = shift_labels[i, start_s : start_s + num_kd]
            mask = lab_slice != -100
            if not mask.any():
                continue
            active_s = s_slice[mask]
            active_t = t_slice[mask].to(device)
            if active_s.numel() == 0:
                continue
            p_s = F.log_softmax(active_s / self.kd_temperature, dim=-1)
            p_t = F.softmax(active_t / self.kd_temperature, dim=-1)
            kd_i = F.kl_div(p_s, p_t, reduction="batchmean", log_target=False) * (self.kd_temperature ** 2)
            kd_losses.append(kd_i)

        if not kd_losses:
            kd_loss = torch.tensor(0.0, device=device, dtype=task_loss.dtype)
        else:
            kd_loss = torch.stack(kd_losses).mean()
        loss = task_loss + self.kd_alpha * kd_loss
        return (loss, outputs) if return_outputs else loss


class KDDynamicSFTTrainer(KDSFTTrainer, DynamicSFTTrainer):
    """
    Trainer kết hợp:
    - Dynamic batching từ DynamicSFTTrainer (get_train_dataloader)
    - Knowledge Distillation từ KDSFTTrainer (compute_loss)

    Thứ tự kế thừa (KDSFTTrainer trước) đảm bảo dùng compute_loss của KD,
    và vì DynamicSFTTrainer chỉ override get_train_dataloader nên logic dynamic batch vẫn được dùng.
    """
    pass


class UnslothMedicalMTTrainer:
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
        self.teacher_model = None
        self.tokenizer = None

    def _load_env(self):
        """Load biến môi trường từ file .env nếu có."""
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

    def _login_wandb(self):
        """Đăng nhập Weights & Biases từ biến môi trường WANDB_API_KEY."""
        try:
            import wandb
        except Exception as exc:  # pragma: no cover - cảnh báo thiếu phụ thuộc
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

    def _load_config(self, config_path: str) -> Dict:
        """Load cấu hình từ file JSON"""
        config_file = Path(config_path)
        if not config_file.exists():
            raise FileNotFoundError(f"Config file not found: {config_path}")
        
        with open(config_file, 'r', encoding='utf-8') as f:
            config = json.load(f)
        
        print(f"✅ Đã load config từ {config_path}")

        # Thiết lập cache dir cho HuggingFace nếu được cấu hình
        cache_dir = config.get("cache_dir")
        if cache_dir:
            cache_path = (Path(config_path).parent / cache_dir).resolve()
            cache_path.mkdir(parents=True, exist_ok=True)
            os.environ.setdefault("HF_HOME", str(cache_path))
            os.environ.setdefault("TRANSFORMERS_CACHE", str(cache_path))
            os.environ.setdefault("HF_DATASETS_CACHE", str(cache_path / "datasets"))
            print(f"📁 Model cache dir: {cache_path}")

        return config

    def _get_dtype(self) -> torch.dtype:
        """Chuyển đổi dtype string sang torch.dtype"""
        dtype_str = self.config["model"].get("dtype", "float32")
        dtype_map = {
            "float32": torch.float32,
            "float16": torch.float16,
            "bfloat16": torch.bfloat16,
        }
        return dtype_map.get(dtype_str, torch.float32)

    def load_model(self):
        """Load model với Unsloth và cấu hình LoRA từ config"""
        model_config = self.config["model"]
        lora_config = self.config["lora"]
        
        model_name = model_config["model_name"]
        max_seq_length = model_config["max_seq_length"]
        dtype = self._get_dtype()
        cache_dir = os.environ.get("HF_HOME") or None
        
        print(f"\n{'='*70}")
        print(f"📦 ĐANG LOAD MODEL")
        print("="*70)
        print(f"   Model: {model_name}")
        print(f"   Max sequence length: {max_seq_length}")
        print(f"   Dtype: {dtype}")
        if cache_dir:
            print(f"   Cache dir: {cache_dir}")

        # Mỗi tiến trình tự load vào đúng GPU của mình để tránh lỗi multi-device 4/8bit.
        device_map = {"": torch.cuda.current_device()} if torch.cuda.is_available() else None
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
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

        # Áp dụng LoRA
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_config["lora_r"],
            target_modules=lora_config["target_modules"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            bias=lora_config["bias"],
            use_gradient_checkpointing=lora_config["use_gradient_checkpointing"],
            random_state=lora_config["random_state"],
            use_rslora=lora_config["use_rslora"],
            loftq_config=lora_config["loftq_config"],
        )

        # ===== Làm embed_tokens trainable full (config qua lora.train_full_embed_tokens) =====
        if lora_config.get("train_full_embed_tokens", False):
            try:
                embed = self.model.get_input_embeddings()
                if embed is not None and hasattr(embed, "weight"):
                    embed.weight.requires_grad_(True)
                    print("   ✅ Đã bật train full cho embed_tokens (toàn bộ embedding matrix).")
            except Exception as e:
                print(f"   ⚠️ Không thể bật train full cho embed_tokens: {e}")

        print("   ✅ Model đã sẵn sàng!")
        print("   ℹ️  Model sẽ được compile bởi SFTConfig nếu torch_compile=True")
        return self.model, self.tokenizer

    def load_teacher_model(self):
        """Load teacher model for KD if configured"""
        kd_config = self.config.get("knowledge_distillation", {})
        if not kd_config.get("enabled", False):
            return None
            
        teacher_name = kd_config.get("teacher_model_name")
        if not teacher_name:
            print("⚠️ KD enabled but teacher_model_name not specified. Skipping KD.")
            return None
            
        print(f"\n{'='*70}")
        print(f"👨‍🏫 ĐANG LOAD TEACHER MODEL (KD)")
        print("="*70)
        print(f"   Teacher: {teacher_name}")
        
        dtype = self._get_dtype()
        max_seq_length = self.config["model"]["max_seq_length"]
        
        # Load teacher
        try:
            # Check for quantization settings for teacher in config, default to False
            load_in_4bit = kd_config.get("load_in_4bit", False)
            load_in_8bit = kd_config.get("load_in_8bit", False)
            device_map = "cuda" if torch.cuda.is_available() else None
            cache_dir = os.environ.get("HF_HOME") or None

            self.teacher_model, _ = FastLanguageModel.from_pretrained(
                model_name=teacher_name,
                max_seq_length=max_seq_length,
                dtype=dtype,
                device_map=device_map,
                load_in_4bit=load_in_4bit,
                load_in_8bit=load_in_8bit,
                cache_dir=cache_dir,
            )
            
            # Disable gradients
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            self.teacher_model.eval()
            
            print("   ✅ Teacher Model đã sẵn sàng!")
            return self.teacher_model
        except Exception as e:
            print(f"   ❌ Lỗi khi load teacher model: {e}")
            return None


    def _load_model_from_checkpoint(self, checkpoint_path: str):
        """
        Load model từ checkpoint để resume training
        
        Args:
            checkpoint_path: Đường dẫn đến checkpoint
        """
        model_config = self.config["model"]
        max_seq_length = model_config["max_seq_length"]
        dtype = self._get_dtype()
        
        print(f"\n{'='*70}")
        print(f"📦 ĐANG LOAD MODEL TỪ CHECKPOINT (Native Unsloth)")
        print("="*70)
        print(f"   Checkpoint: {checkpoint_path}")
        print(f"   Max sequence length: {max_seq_length}")
        print(f"   Dtype: {dtype}")
        
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Load trực tiếp checkpoint bằng FastLanguageModel
        # Unsloth sẽ tự đọc adapter_config.json và load base model tương ứng
        cache_dir = os.environ.get("HF_HOME") or None
        self.model, self.tokenizer = FastLanguageModel.from_pretrained(
            model_name=str(checkpoint_path),
            max_seq_length=max_seq_length,
            dtype=dtype,
            device_map=None,
            load_in_4bit=False,
            load_in_8bit=False,
            cache_dir=cache_dir,
        )
        
        # QUAN TRỌNG: Chuyển sang chế độ training
        print("   ⚙️  Switching to training mode via FastLanguageModel.for_training()...")
        FastLanguageModel.for_training(self.model)

        # Print info
        trainable_params, all_param = self.model.get_nb_trainable_parameters()
        print(f"   📊 Trainable params: {trainable_params:,d} || All params: {all_param:,d} || Trainable%: {100 * trainable_params / all_param:.4f}%")
        
        print("   ✅ Model đã load từ checkpoint và sẵn sàng train!")
        return self.model, self.tokenizer

    def _create_training_args(self) -> SFTConfig:
        """Tạo training arguments từ config"""
        model_config = self.config["model"]
        training_config = self.config["training"]
        per_device_batch = training_config.get(
            "batch_size", training_config.get("per_gpu_batch_size")
        )
        if per_device_batch is None:
            raise ValueError("Config missing 'batch_size' or 'per_gpu_batch_size'")
        
        # Đọc per_device_eval_batch_size riêng, fallback về per_device_batch nếu không có
        per_device_eval_batch = training_config.get(
            "per_device_eval_batch_size", per_device_batch
        )
        
        # Đọc gradient_accumulation_steps với default là 1
        gradient_accumulation_steps = training_config.get("gradient_accumulation_steps", 1)
        
        # Debug print để xác nhận giá trị
        print(f"\n   📊 Training Config Values:")
        print(f"   - per_device_train_batch_size: {per_device_batch}")
        print(f"   - per_device_eval_batch_size: {per_device_eval_batch}")
        print(f"   - gradient_accumulation_steps: {gradient_accumulation_steps}")

        # TRL defaults eos_token to "<EOS_TOKEN>" which is not in Qwen vocab.
        # Force using tokenizer's EOS to avoid validation error.
        eos_token = getattr(self.tokenizer, "eos_token", None)
        eos_token_id = getattr(self.tokenizer, "eos_token_id", None)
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
            # Set ddp_find_unused_parameters to False to avoid DDP issues with gradient checkpointing
            # This works better with static graph
            ddp_find_unused_parameters=False,
        )

    def _print_training_info(self, train_dataset, eval_dataset):
        """In thông tin huấn luyện"""
        training_config = self.config["training"]
        per_device_batch = training_config.get(
            "batch_size", training_config.get("per_gpu_batch_size")
        )
        # Số tiến trình / GPU khi chạy với Accelerate/torchrun
        world_size = 1
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            world_size = torch.distributed.get_world_size()
        
        print(f"\n{'='*70}")
        print(f"📊 THÔNG TIN HUẤN LUYỆN")
        print("="*70)
        print(f"   Train samples: {len(train_dataset)}")
        print(f"   Val samples: {len(eval_dataset)}")
        print(f"   Epochs: {training_config['num_train_epochs']}")
        print(f"   Batch size (per device): {per_device_batch}")
        print(f"   Gradient accumulation: {training_config['gradient_accumulation_steps']}")
        print(f"   World size (num processes): {world_size}")
        print(f"   Effective batch size: {per_device_batch * training_config['gradient_accumulation_steps'] * world_size}")
        print(f"   Learning rate: {training_config['learning_rate']}")
        print(f"   Warmup ratio: {training_config['warmup_ratio']}")
        print(f"   Output dir: {training_config['output_dir']}")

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
        
        # Load teacher model if KD enabled
        self.load_teacher_model()
        
        # Load datasets
        data_config = self.config["data"]
        max_seq_length = self.config["model"]["max_seq_length"]

        # Nếu bật KD, dùng thêm cột tiếng Anh làm teacher_column
        kd_config = self.config.get("knowledge_distillation", {})
        teacher_column = "Tiếng Anh" if kd_config.get("enabled", False) else None

        max_train_samples = data_config.get("max_train_samples")  # None = full data; int = subset
        if max_train_samples is not None:
            print(f"\n   📌 Chỉ dùng subset: max_train_samples = {max_train_samples}")
        train_dataset = BidirectionalDataset(
            data_config.get("train_csv_paths"),
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=teacher_column,
            direction="ba2vi",
            max_seq_length=max_seq_length,
            max_lines=max_train_samples,
        )
        eval_dataset = BidirectionalDataset(
            data_config["val_csv_path"],
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=teacher_column,
            direction="ba2vi",
            max_seq_length=max_seq_length,
        )

        data_collator = QwenChatCollator(self.tokenizer, max_seq_length=max_seq_length)
        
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
        callbacks.append(ForceBatchSizeCallback(
            per_device_batch_size=per_device_batch,
            per_device_eval_batch_size=per_device_eval_batch,
            gradient_accumulation_steps=gradient_accumulation_steps
        ))
        # Giữ UNSLOTH_RETURN_LOGITS=1 khi dùng KD (unslothai/unsloth#3071)
        if self.config.get("knowledge_distillation", {}).get("enabled", False) and self.teacher_model is not None:
            callbacks.append(UnslothReturnLogitsCallback())
        if torch.distributed.is_initialized() or (torch.distributed.is_available() and torch.cuda.device_count() > 1):
            callbacks.append(DDPStaticGraphCallback())
        
        # Determine which trainer class to use
        trainer_cls = DynamicSFTTrainer
        trainer_kwargs = {
            "max_tokens_per_batch": training_config.get("max_tokens_per_batch", 20480),
            "mode": training_config.get("batch_mode", "random"),
            "batch_size_multiple": training_config.get("batch_size_multiple", 8),
        }

        kd_config = self.config.get("knowledge_distillation", {})
        if kd_config.get("enabled", False) and self.teacher_model is not None:
            trainer_cls = KDDynamicSFTTrainer
            trainer_kwargs.update({
                "teacher_model": self.teacher_model,
                "kd_alpha": kd_config.get("alpha", 0.5),
                "kd_temperature": kd_config.get("temperature", 2.0),
                # Unsloth chỉ set UNSLOTH_RETURN_LOGITS=1 trong __init__ khi có compute_metrics (issue #3071)
                "compute_metrics": lambda pred: {},
            })
            print(f"   🚀 Using KDDynamicSFTTrainer with alpha={trainer_kwargs['kd_alpha']}, temp={trainer_kwargs['kd_temperature']}")
        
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
    
    parser = argparse.ArgumentParser(description="Train Medical MT model với Unsloth")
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
    trainer = UnslothMedicalMTTrainer(config_path=args.config)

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