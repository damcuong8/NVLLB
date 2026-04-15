import os
os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
os.environ["UNSLOTH_DISABLE_FAST_GENERATION"] = "1"

# Reduce CUDA allocator fragmentation (helps when you hit CUDA OOM)
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import json
from collections import Counter

from pathlib import Path
from typing import Dict

import torch
from torch.nn.parallel import DistributedDataParallel as DDP
from transformers import TrainerCallback
from peft import PeftModel
import torch.nn.functional as F
from unsloth import FastLanguageModel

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
    get_torch_dtype,
    get_cache_dir,
    create_training_args,
    print_training_info,
    apply_teacher_torch_compile_if_configured,
)


class KDSFTTrainer(SFTTrainer):
    """
    Custom SFTTrainer with Knowledge Distillation support.
    Computes loss as: TaskLoss + alpha * KDLoss
    """
    def __init__(self, teacher_model=None, kd_alpha=0.5, kd_temperature=1.0, *args, **kwargs):
        # SFTTrainer không có tham số text_tokenizer — lấy ra để fallback trong _get_end_think_token_id
        self._text_tokenizer = kwargs.pop("text_tokenizer", None)
        super().__init__(*args, **kwargs)
        # Đảm bảo self.tokenizer luôn là text tokenizer thuần
        if getattr(self, "tokenizer", None) is None and self._text_tokenizer is not None:
            self.tokenizer = self._text_tokenizer
        if getattr(self, "tokenizer", None) is None:
            proc = getattr(self, "processing_class", None)
            if proc is not None:
                # Nếu processing_class là processor (vd: Qwen3VLProcessor), lấy nested tokenizer
                nested = getattr(proc, "tokenizer", None)
                if nested is not None and hasattr(nested, "encode"):
                    self.tokenizer = nested
                # Nếu processing_class chính là tokenizer thuần
                elif hasattr(proc, "encode") and hasattr(proc, "convert_tokens_to_ids"):
                    self.tokenizer = proc
        self.teacher_model = teacher_model
        self.kd_alpha = kd_alpha
        self.kd_temperature = kd_temperature
        # compute_loss đã custom, không dùng num_items_in_batch từ Trainer
        self.model_accepts_loss_kwargs = False
        self._end_think_token_id = None
        self._last_kd_len_mismatch_log_step = None
        self._last_task_loss = None
        self._last_kd_loss = None
        self._last_total_loss = None
        # Mã ngắn để W&B/terminal biết vì sao kd_loss=0 (xem KD_DEBUG)
        self._last_kd_status = "init"
        self._kd_debug = os.environ.get("KD_DEBUG", "").strip().lower() in ("1", "true", "yes")
        self._kd_debug_logs_left = int(os.environ.get("KD_DEBUG_MAX_LOGS", "200"))

        # Không dùng `if self.teacher_model:` — torch.compile bọc model không an toàn khi ép bool (__len__).
        if self.teacher_model is not None:
            self.teacher_model.eval()
            print(f"   🎓 KD Enabled: alpha={kd_alpha}, temperature={kd_temperature}")

    def _kd_debug_print(self, msg: str) -> None:
        if not self._kd_debug or self._kd_debug_logs_left <= 0:
            return
        self._kd_debug_logs_left -= 1
        print(msg)

    def log(self, logs, start_time=None):
        extra = {}
        if self._last_task_loss is not None:
            extra["train/task_loss"] = float(self._last_task_loss)
        if self._last_kd_loss is not None:
            extra["train/kd_loss"] = float(self._last_kd_loss)
        if self._last_total_loss is not None:
            extra["train/total_loss"] = float(self._last_total_loss)
        if getattr(self, "_last_kd_status", None) is not None:
            extra["train/kd_status"] = str(self._last_kd_status)

        logs = {**logs, **extra}
        return super().log(logs, start_time=start_time)

    def _get_end_think_token_id(self) -> int:
        if self._end_think_token_id is not None:
            return self._end_think_token_id

        tok = getattr(self, "tokenizer", None)
        if tok is None:
            # Fallback 1: thử processing_class.tokenizer (khi processing_class là processor)
            proc = getattr(self, "processing_class", None)
            nested = getattr(proc, "tokenizer", None) if proc is not None else None
            if nested is not None and hasattr(nested, "encode"):
                self.tokenizer = nested
                tok = nested
        if tok is None:
            # Fallback 2: thử processing_class chính là tokenizer thuần
            proc = getattr(self, "processing_class", None)
            if proc is not None and hasattr(proc, "encode") and hasattr(proc, "convert_tokens_to_ids"):
                self.tokenizer = proc
                tok = proc
        if tok is None:
            # Fallback 3: thử _text_tokenizer (do KDDynamicSFTTrainer/DynamicSFTTrainer set)
            tok = getattr(self, "_text_tokenizer", None)
            if tok is not None:
                self.tokenizer = tok
        if tok is None:
            raise RuntimeError(
                "KDSFTTrainer.tokenizer is None; cannot derive </think> token id. "
                "Hãy đảm bảo truyền processing_class hoặc tokenizer khi khởi tạo trainer."
            )

        token = "</think>"
        tid = tok.convert_tokens_to_ids(token)
        if tid is None or (getattr(tok, "unk_token_id", None) is not None and tid == tok.unk_token_id):
            ids = tok.encode(token, add_special_tokens=False)
            if not ids:
                raise RuntimeError("Tokenizer cannot encode '</think>' (got empty ids).")
            if len(ids) != 1:
                raise RuntimeError(f"Tokenizer encodes '</think>' into multiple ids: {ids}")
            tid = ids[0]

        self._end_think_token_id = int(tid)
        return self._end_think_token_id

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        gs = getattr(getattr(self, "state", None), "global_step", None)
        # If no teacher, fallback to standard SFT loss
        if self.teacher_model is None:
            self._last_kd_status = "no_teacher"
            self._kd_debug_print(f"[KD_DEBUG] global_step={gs} status=no_teacher (teacher_model is None)")
            base_loss = super().compute_loss(model, inputs, return_outputs=return_outputs, **kwargs)
            if return_outputs:
                loss_value, outputs = base_loss
            else:
                loss_value = base_loss
                outputs = None

            self._last_task_loss = loss_value.detach()
            self._last_kd_loss = torch.tensor(0.0, device=loss_value.device)
            self._last_total_loss = loss_value.detach()
            return (loss_value, outputs) if return_outputs else loss_value

        # Tách các field text/teacher ra khỏi inputs
        teacher_input_ids = inputs.pop("teacher_input_ids", None)
        teacher_attention_mask = inputs.pop("teacher_attention_mask", None)
        _ = inputs.pop("teacher_text", None)
        _ = inputs.pop("src_text", None)
        tgt_texts = inputs.pop("tgt_text", None)

        # KD từ token ngay sau </think> trở đi — prompt student/teacher khác độ dài nên căn theo end think
        END_THINK_TOKEN_ID = self._get_end_think_token_id()
        student_input_ids = inputs["input_ids"]
        student_attention_mask = inputs.get("attention_mask")
        
        if student_attention_mask is None:
            student_attention_mask = torch.ones_like(student_input_ids, dtype=torch.long, device=student_input_ids.device)
            
        B, Ls = student_input_ids.shape
        device = student_input_ids.device

        # Tìm vị trí token </think> của Student
        match_s = (student_input_ids == END_THINK_TOKEN_ID) & (student_attention_mask == 1)
        arange_s = torch.arange(Ls, device=device, dtype=torch.long).unsqueeze(0).expand(B, -1)
        student_end_think_pos = torch.where(match_s, arange_s, Ls).min(dim=1)[0]

        # Tìm vị trí token </think> của Teacher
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

        # === 1. TÍNH TOÁN TRƯỚC VỊ TRÍ KD VÀ CÁC MASK ĐỂ TỐI ƯU VRAM ===
        # Thay vì tính sau khi chạy model, ta tính trước để lược bỏ hoàn toàn 
        # phần forward của Teacher nếu batch này không có token KD nào hợp lệ.
        len_s = (Ls - 1) - student_end_think_pos
        len_t = (Lt - 1) - teacher_end_think_pos
        
        # Nếu đã cùng tgt_text mà độ dài sau </think> lệch nhau thì bỏ KD sample đó và log
        mismatch = (len_s != len_t) & (len_s > 0) & (len_t > 0)
        if mismatch.any():
            step = getattr(getattr(self, "state", None), "global_step", None)
            # throttle: log tối đa 1 lần / step
            if step != self._last_kd_len_mismatch_log_step:
                self._last_kd_len_mismatch_log_step = step
                idxs = torch.nonzero(mismatch, as_tuple=False).squeeze(-1).tolist()
                preview = idxs[:5]
                extra = "" if len(idxs) <= 5 else f" (+{len(idxs)-5} more)"
                msg = f"[KD] length mismatch after </think>: {len(idxs)}/{B} samples. idx={preview}{extra}"
                if tgt_texts is not None and len(preview) > 0:
                    try:
                        msg += f"; tgt_preview='{str(tgt_texts[preview[0]])[:80]}'"
                    except Exception:
                        pass
                print(msg)

        # Chặn KD khi bị mismatch
        num_kd = torch.where(mismatch, torch.zeros_like(len_s), torch.clamp(torch.min(len_s, len_t), min=0))
        max_kd_len = num_kd.max().item()

        run_kd = (teacher_input_ids is not None) and (Lt > 0) and (max_kd_len > 0)
        final_mask = None
        idx_s = None
        idx_t = None
        batch_idx = None
        seq_range_idx = None
        
        if run_kd:
            seq_idx = torch.arange(max_kd_len, device=device).unsqueeze(0).expand(B, -1)
            valid_length_mask = seq_idx < num_kd.unsqueeze(1)
            
            idx_s = student_end_think_pos.unsqueeze(1) + seq_idx
            idx_t = teacher_end_think_pos.unsqueeze(1) + seq_idx
            
            # Clamp để không bị lỗi out-of-bounds lúc trích xuất
            idx_s = torch.clamp(idx_s, max=(Ls - 2)) 
            idx_t = torch.clamp(idx_t, max=(Lt - 2))

            labels = inputs["labels"]
            shift_labels = labels[..., 1:].contiguous()
            aligned_labels = torch.gather(shift_labels, 1, idx_s)
            
            # Mask cuối cùng: Phải nằm trong vùng độ dài KD VÀ có label khác -100
            final_mask = valid_length_mask & (aligned_labels != -100)
            if not final_mask.any():
                run_kd = False
            else:
                batch_idx, seq_range_idx = final_mask.nonzero(as_tuple=True)

        # FORCE: Unsloth resets this env var to "0" during evaluation and generate steps. 
        # We MUST force it to "1" right before the forward pass so the compiled module 
        # actually returns logits instead of EMPTY_LOGITS.
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

        # === 2. FORWARD TEACHER (LUÔN CHẠY NHƯ CŨ) VÀ CẮT LOGIT LẬP TỨC ĐỂ TRÁNH PEAK MEMORY ===
        active_t_logits = None
        V_t = 0
        with torch.no_grad():
            if teacher_input_ids is not None:
                t_device = next(self.teacher_model.parameters()).device
                teacher_kwargs = {"input_ids": teacher_input_ids.to(t_device)}
                if teacher_attention_mask is not None:
                    teacher_kwargs["attention_mask"] = teacher_attention_mask.to(t_device)
                teacher_outputs = self.teacher_model(**teacher_kwargs)
            else:
                teacher_outputs = self.teacher_model(**inputs)

            V_t = teacher_outputs.logits.size(-1)
            
            if run_kd:
                # Cắt trực tiếp logit cần thiết mà không tạo copy lớn (bỏ contiguous)
                real_seq_idx_t = idx_t[batch_idx, seq_range_idx]
                
                # Tương thích nếu Teacher ở device khác Student (e.g. GPU 0 vs GPU 1)
                t_device = teacher_outputs.logits.device
                b_idx_t = batch_idx.to(t_device)
                seq_idx_t = real_seq_idx_t.to(t_device)
                
                # Fetch trực tiếp -> chuyển về device của Student 
                active_t_logits = teacher_outputs.logits[b_idx_t, seq_idx_t].to(device)
                
            # Giải phóng Teacher output cồng kềnh ngay lập tức
            del teacher_outputs

        # === 3. FORWARD STUDENT ===
        outputs = model(**inputs)
        task_loss = outputs.loss if outputs.loss is not None else torch.tensor(0.0, device=device)

        # Trả về luôn nếu không thể KD
        if not run_kd:
            if teacher_input_ids is None or Lt <= 0:
                self._last_kd_status = "no_teacher_input_ids" if teacher_input_ids is None else "empty_teacher_seq"
                self._kd_debug_print(
                    f"[KD_DEBUG] global_step={gs} status={self._last_kd_status} "
                    f"teacher_input_ids_is_none={teacher_input_ids is None} Lt={Lt} B={B} Ls={Ls}"
                )
            elif max_kd_len <= 0:
                n_miss_s = int((student_end_think_pos >= Ls).sum().item())
                n_miss_t = int((teacher_end_think_pos >= Lt).sum().item()) if Lt > 0 else B
                n_mismatch = int(mismatch.sum().item())
                self._last_kd_status = "no_kd_span"
                self._kd_debug_print(
                    f"[KD_DEBUG] global_step={gs} status=no_kd_span max_kd_len=0 "
                    f"batch_missing_</redacted_thinking>_student={n_miss_s}/{B} "
                    f"teacher={n_miss_t}/{B} mismatch_after_think={n_mismatch}"
                )
            else:
                self._last_kd_status = "no_kd_labels"
                self._kd_debug_print(f"[KD_DEBUG] global_step={gs} status=no_kd_labels (final_mask empty)")
            
            self._last_task_loss = task_loss.detach()
            self._last_kd_loss = torch.tensor(0.0, device=task_loss.device)
            self._last_total_loss = task_loss.detach()
            return (task_loss, outputs) if return_outputs else task_loss

        # === 4. CHẮT LỌC VÀ TÍNH KD LOSS MÀ KHÔNG DÙNG .CONTIGUOUS CHIA SẺ VRAM ===
        V_s = outputs.logits.size(-1)
        V_min = min(V_s, V_t)
        
        real_seq_idx_s = idx_s[batch_idx, seq_range_idx]
        active_s_logits = outputs.logits[batch_idx, real_seq_idx_s]
        
        # Đồng bộ vocab size phòng trường hợp Student/Teacher khác nhau
        active_s_logits = active_s_logits[:, :V_min]
        active_t_logits = active_t_logits[:, :V_min]

        # TÍNH KL DIVERGENCE: Ép `.float()` 2 lần để khử hoàn toàn NaN, Overflow từ fp16/bf16
        p_s = F.log_softmax(active_s_logits.float() / self.kd_temperature, dim=-1)
        p_t = F.softmax(active_t_logits.float() / self.kd_temperature, dim=-1)
        
        kd_loss = F.kl_div(p_s, p_t, reduction="batchmean", log_target=False) * (self.kd_temperature ** 2)

        # Tổng hợp Loss
        loss = task_loss + self.kd_alpha * kd_loss
        n_active = int(final_mask.sum().item())
        self._last_kd_status = "kd_ok"
        self._kd_debug_print(
            f"[KD_DEBUG] global_step={gs} status=kd_ok kd_loss={float(kd_loss.detach())} "
            f"task_loss={float(task_loss.detach())} kd_tokens={n_active} V_min={V_min}"
        )
        self._last_task_loss = task_loss.detach()
        self._last_kd_loss = kd_loss.detach()
        self._last_total_loss = loss.detach()
        
        return (loss, outputs) if return_outputs else loss


class KDDynamicSFTTrainer(KDSFTTrainer, DynamicSFTTrainer):
    """
    Trainer kết hợp:
    - Dynamic batching / bucket theo file từ DynamicSFTTrainer (get_train_dataloader)
    - Knowledge Distillation từ KDSFTTrainer (compute_loss)
    
    Thứ tự kế thừa (KDSFTTrainer trước) đảm bảo dùng compute_loss của KD,
    và vì DynamicSFTTrainer chỉ override get_train_dataloader nên logic bucket vẫn được dùng.
    """
    pass


class BahnarT2TTTrainer:
    """Trainer cho Medical MT sử dụng HuggingFace và LoRA"""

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
        load_env_file()

    def _login_wandb(self):
        """Đăng nhập Weights & Biases từ biến môi trường WANDB_API_KEY."""
        login_wandb()

    def _load_config(self, config_path: str) -> Dict:
        """Load cấu hình từ file JSON"""
        return load_json_config(config_path, setup_cache_env=False)

    def _get_dtype(self) -> torch.dtype:
        """Chuyển đổi dtype string sang torch.dtype"""
        return get_torch_dtype(self.config)

    def _get_cache_dir(self):
        """Lấy cache_dir từ config (ưu tiên root cache_dir, fallback model.cache_dir)."""
        return get_cache_dir(self.config)

    def _resolve_text_tokenizer(self, tokenizer_like):
        """
        Unsloth đôi khi trả về processor (vd: Qwen3VLProcessor) thay vì tokenizer thuần.
        Dataset/collator hiện dùng API text tokenizer (.encode/.pad/.eos_token),
        nên cần unwrap về tokenizer con khi có.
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
        model_config = self.config["model"]
        lora_config = self.config["lora"]
        
        model_name = model_config["model_name"]
        max_seq_length = model_config["max_seq_length"]
        dtype = self._get_dtype()
        cache_dir = self._get_cache_dir()
        
        print(f"\n{'='*70}")
        print(f"📦 ĐANG LOAD MODEL (Unsloth)")
        print("="*70)
        print(f"   Model: {model_name}")
        print(f"   Max sequence length: {max_seq_length}")
        print(f"   Dtype: {dtype}")
        if cache_dir:
            print(f"   Cache dir: {cache_dir}")

        # Mỗi tiến trình tự load để tránh lỗi multi-device khi quant.
        self.model, tokenizer_like = FastLanguageModel.from_pretrained(
            model_name=model_name,
            max_seq_length=max_seq_length,
            dtype=dtype,
            device_map=None,
            load_in_4bit=model_config.get("load_in_4bit", False),
            load_in_8bit=model_config.get("load_in_8bit", False),
            cache_dir=cache_dir,
        )
        self.tokenizer = self._resolve_text_tokenizer(tokenizer_like)

        print("\n   Cấu hình LoRA adapters...")
        print(f"   - LoRA r: {lora_config['lora_r']}")
        print(f"   - LoRA alpha: {lora_config['lora_alpha']}")
        print(f"   - LoRA dropout: {lora_config['lora_dropout']}")

        # Áp dụng LoRA (native Unsloth)
        self.model = FastLanguageModel.get_peft_model(
            self.model,
            r=lora_config["lora_r"],
            target_modules=lora_config["target_modules"],
            lora_alpha=lora_config["lora_alpha"],
            lora_dropout=lora_config["lora_dropout"],
            bias=lora_config["bias"],
            use_gradient_checkpointing=lora_config.get("use_gradient_checkpointing", False),
            random_state=lora_config.get("random_state", 3407),
            use_rslora=lora_config.get("use_rslora", False),
            loftq_config=lora_config.get("loftq_config") or {},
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
        
        # Dtype teacher
        teacher_dtype = self._get_dtype()
        print(f"   Dtype: {teacher_dtype}")

        max_seq_length = self.config["model"]["max_seq_length"]

        # Load teacher với Unsloth
        try:
            cache_dir = self._get_cache_dir()
            self.teacher_model, _ = FastLanguageModel.from_pretrained(
                model_name=teacher_name,
                max_seq_length=max_seq_length,
                dtype=teacher_dtype,
                device_map="cuda" if torch.cuda.is_available() else None,
                load_in_4bit=kd_config.get("load_in_4bit", False),
                load_in_8bit=kd_config.get("load_in_8bit", False),
                cache_dir=cache_dir,
            )
            
            # Load LoRA adapter cho teacher nếu có
            teacher_lora_path = kd_config.get("teacher_lora_adapter_path")
            if teacher_lora_path:
                teacher_lora_path = Path(teacher_lora_path)
                if teacher_lora_path.exists():
                    print(f"\n   Loading LoRA adapter cho teacher từ: {teacher_lora_path}")
                    try:
                        self.teacher_model = PeftModel.from_pretrained(
                            self.teacher_model, 
                            str(teacher_lora_path)
                        )
                        print("   ✅ Đã load LoRA adapter cho teacher!")
                    except Exception as e:
                        print(f"   ⚠️ Không thể load LoRA adapter cho teacher: {e}")
                else:
                    print(f"   ⚠️ Teacher LoRA path không tồn tại: {teacher_lora_path}")
            
            # Disable gradients
            for param in self.teacher_model.parameters():
                param.requires_grad = False
            self.teacher_model.eval()

            self.teacher_model = apply_teacher_torch_compile_if_configured(
                self.teacher_model, kd_config
            )

            print("   ✅ Teacher Model đã sẵn sàng!")
            return self.teacher_model
        except Exception as e:
            print(f"   ❌ Lỗi khi load teacher model: {e}")
            import traceback
            traceback.print_exc()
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

        cache_dir = self._get_cache_dir()
        self.model, tokenizer_like = FastLanguageModel.from_pretrained(
            model_name=str(checkpoint_path),
            max_seq_length=max_seq_length,
            dtype=dtype,
            device_map=None,
            load_in_4bit=model_config.get("load_in_4bit", False),
            load_in_8bit=model_config.get("load_in_8bit", False),
            cache_dir=cache_dir,
        )
        self.tokenizer = self._resolve_text_tokenizer(tokenizer_like)

        print("   ⚙️  Switching to training mode via FastLanguageModel.for_training()...")
        FastLanguageModel.for_training(self.model)

        trainable_params, all_param = self.model.get_nb_trainable_parameters()
        print(f"   📊 Trainable params: {trainable_params:,d} || All params: {all_param:,d} || Trainable%: {100 * trainable_params / all_param:.4f}%")

        print("   ✅ Model đã load từ checkpoint và sẵn sàng train!")
        return self.model, self.tokenizer

    def _create_training_args(self) -> SFTConfig:
        """Tạo training arguments từ config"""
        return create_training_args(self.config, self.tokenizer)

    def _print_training_info(self, train_dataset, eval_dataset):
        """In thông tin huấn luyện"""
        print_training_info(self.config, train_dataset, eval_dataset)

    def train(self, resume_from_checkpoint=None):
        """
        Huấn luyện model sử dụng cấu hình từ config
        
        Args:
            resume_from_checkpoint: Đường dẫn đến checkpoint để resume training.
                                   Có thể là:
                                   - Đường dẫn đến checkpoint directory (e.g., "./vlsp_medical_mt/checkpoint-1000")
                                   - None để bắt đầu training mới
        """
        # Đăng nhập W&B nếu có key
        self._login_wandb()

        # Load model
        self.load_model()
        
        # Load teacher model if KD enabled
        self.load_teacher_model()
        
        # Load datasets
        data_config = self.config["data"]
        max_seq_length = self.config["model"]["max_seq_length"]

        # Nếu bật KD, dùng thêm cột tiếng Anh làm teacher_column
        kd_config = self.config.get("knowledge_distillation", {})
        kd_enabled = bool(kd_config.get("enabled", False))
        teacher_column = "Tiếng Anh" if kd_enabled else None

        train_dataset = BidirectionalDataset(
            data_config.get("train_csv_paths"),
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=teacher_column,
            direction="ba2vi",
            max_seq_length=max_seq_length,
            kd_enabled=kd_enabled,
        )
        eval_dataset = BidirectionalDataset(
            data_config["val_csv_path"],
            self.tokenizer,
            src_column="Tiếng Bahnar",
            tgt_column="Tiếng Việt",
            teacher_column=teacher_column,
            direction="ba2vi",
            max_seq_length=max_seq_length,
            kd_enabled=kd_enabled,
        )

        data_collator = QwenChatCollator(
            self.tokenizer,
            max_seq_length=max_seq_length,
            kd_enabled=kd_enabled,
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
        
        # Determine which trainer class to use
        use_dynamic_batching = training_config.get("use_dynamic_batching", True)
        trainer_cls = DynamicSFTTrainer if use_dynamic_batching else SFTTrainer
        trainer_kwargs = {}
        if use_dynamic_batching:
            trainer_kwargs.update({
                "max_tokens_per_batch": training_config.get("max_tokens_per_batch", 20480),
                "mode": training_config.get("batch_mode", "random"),
                "batch_size_multiple": training_config.get("batch_size_multiple", 8),
                "dataloader_num_workers": training_config.get("dataloader_num_workers", 8),
                "dataloader_prefetch_factor": training_config.get("dataloader_prefetch_factor", 2),
                "dataloader_pin_memory": training_config.get("dataloader_pin_memory", True),
            })
            print(
                "   📦 Dynamic batching enabled: "
                f"mode={trainer_kwargs['mode']}, "
                f"max_tokens_per_batch={trainer_kwargs['max_tokens_per_batch']}, "
                f"batch_size_multiple={trainer_kwargs['batch_size_multiple']}"
            )
        else:
            print("   📦 Dynamic batching disabled: using standard fixed batch sampler.")
        
        kd_config = self.config.get("knowledge_distillation", {})
        if kd_config.get("enabled", False) and self.teacher_model is not None:
            # Dùng trainer mix theo chế độ batching.
            trainer_cls = KDDynamicSFTTrainer if use_dynamic_batching else KDSFTTrainer
            kd_text_tokenizer = self.tokenizer
            if not (hasattr(kd_text_tokenizer, "encode") and hasattr(kd_text_tokenizer, "convert_tokens_to_ids")):
                kd_text_tokenizer = getattr(self.tokenizer, "tokenizer", None)
            if kd_text_tokenizer is None or not (
                hasattr(kd_text_tokenizer, "encode") and hasattr(kd_text_tokenizer, "convert_tokens_to_ids")
            ):
                raise TypeError(
                    "KD requires a text tokenizer with encode/convert_tokens_to_ids. "
                    f"Got {type(self.tokenizer).__name__}."
                )
            trainer_kwargs.update({
                "teacher_model": self.teacher_model,
                "kd_alpha": kd_config.get("alpha", 0.5),
                "kd_temperature": kd_config.get("temperature", 2.0),
                "text_tokenizer": kd_text_tokenizer,
            })
            print(
                f"   🚀 Using {trainer_cls.__name__} "
                f"with alpha={trainer_kwargs['kd_alpha']}, temp={trainer_kwargs['kd_temperature']}"
            )
        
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
        if resume_from_checkpoint:
            print(f"🔄 TIẾP TỤC HUẤN LUYỆN TỪ CHECKPOINT: {resume_from_checkpoint}")
            print("="*70)
            
            # Transformers đôi khi gặp vấn đề khi load model.safetensors.index.json
            # Hack: Đảm bảo checkpoint path là string tuyệt đối
            checkpoint_path = Path(resume_from_checkpoint).absolute()
            
            # Khi resume từ checkpoint, Transformers sẽ load training args từ checkpoint
            # và có thể override các giá trị mới. 
            # Giải pháp: Cập nhật trainer_state.json với giá trị mới thay vì xóa (vì Transformers cần nó để resume)
            trainer_state_file = checkpoint_path / "trainer_state.json"
            if trainer_state_file.exists():
                print(f"\n   ⚠️  Cập nhật trainer_state.json với batch size mới:")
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
    
    parser = argparse.ArgumentParser(description="Train Medical MT model với HuggingFace + Knowledge Distillation")
    parser.add_argument(
        "--config", 
        type=str, 
        default="config_kd.json",
        help="Đường dẫn đến file config.json"
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        type=str,
        default=None,
        help="Đường dẫn đến checkpoint để resume training (e.g., ./bahnar_viet_t2t/checkpoint-1000)"
    )
    
    args = parser.parse_args()

    import os
    os.environ["TORCH_DISTRIBUTED_DEBUG"] = "DETAIL"
    # Also set here (for safety in spawned processes / different entrypoints)
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    # Unsloth >=2024.11 disables logits by default; KD needs them for compute_loss
    os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
    
    # Khởi tạo trainer từ config.json
    trainer = BahnarT2TTTrainer(config_path=args.config)
    
    # Bắt đầu hoặc resume huấn luyện
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)