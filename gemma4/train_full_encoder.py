import argparse
from pathlib import Path
import os
import math

from trl import SFTConfig, SFTTrainer
from transformers import TrainerCallback
from unsloth import FastModel
from unsloth.trainer import UnslothVisionDataCollator

from dataset import Gemma4S2TDataset, Gemma4S2TDataCollator
import os
os.environ["UNSLOTH_ENABLE_LOGGING"] = "0"
import torch
import torch.nn.functional as F
from model import ModelLoadConfig, load_base_model
from train_utils import (
    build_eval_dataset,
    eval_sft_kwargs,
    load_config,
    setup_wandb_from_config,
    wandb_run_name_base,
)


def unfreeze_audio_encoder(model):
    audio_key = "audio_tower"
    trainable = 0
    for name, param in model.named_parameters():
        if audio_key in name:
            param.requires_grad = True
        if param.requires_grad:
            trainable += param.numel()

    # Let Unsloth enable checkpointing at the wrapped model level.
    # Gemma4AudioModel in this Transformers build does not expose the
    # per-module gradient_checkpointing flag expected by HF's helper.
    return trainable


class PhaseControlCallback(TrainerCallback):
    def __init__(self, phase1_steps):
        self.phase1_steps = phase1_steps
        self.phase1_done = False

    def on_train_begin(self, args, state, control, model, **kwargs):
        if self.phase1_steps > 0:
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = False

    def on_step_begin(self, args, state, control, model, **kwargs):
        if self.phase1_steps > 0 and (not self.phase1_done) and state.global_step >= self.phase1_steps:
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
            self.phase1_done = True
            print(f"\n[PhaseControlCallback] Unfrozen LoRA parameters at step {state.global_step}")


class KDSFTTrainer(SFTTrainer):
    def __init__(
        self,
        *args,
        enable_kd: bool = True,
        kd_temperature: float = 2.0,
        kd_alpha: float = 0.5,
        audio_encoder_lr_scale: float = 1.0,
        **kwargs,
    ):
        self.debug_steps = int(kwargs.pop("debug_steps", 0) or 0)
        self.debug_printed_steps = 0
        self.debug_grad_printed_steps = 0
        super().__init__(*args, **kwargs)
        self.enable_kd = enable_kd
        self.kd_temperature = kd_temperature
        self.kd_alpha = kd_alpha
        self.audio_encoder_lr_scale = float(audio_encoder_lr_scale)

    def _safe_tensor_stats(self, name: str, value):
        if not isinstance(value, torch.Tensor):
            return f"{name}: non_tensor={type(value)}"
        if value.numel() == 0:
            return f"{name}: shape={tuple(value.shape)} empty"

        if value.dtype.is_floating_point:
            total_count = value.numel()
            # Avoid OOM for huge tensors (e.g. logits) by using sampled stats.
            max_sample_elems = 200_000
            sampled = False
            view = value.detach().reshape(-1)
            if total_count > max_sample_elems:
                step = max(1, total_count // max_sample_elems)
                view = view[::step]
                sampled = True

            finite_mask = torch.isfinite(view)
            finite_count = int(finite_mask.sum().item())
            sample_count = view.numel()
            if finite_count > 0:
                finite_vals = view[finite_mask]
                min_val = float(finite_vals.min().item())
                max_val = float(finite_vals.max().item())
                mean_val = float(finite_vals.mean().item())
            else:
                min_val = float("nan")
                max_val = float("nan")
                mean_val = float("nan")
            return (
                f"{name}: shape={tuple(value.shape)} dtype={value.dtype} "
                f"finite(sample)={finite_count}/{sample_count} "
                f"sampled={sampled} min={min_val:.6g} max={max_val:.6g} "
                f"mean={mean_val:.6g}"
            )

        min_val = int(value.min().item())
        max_val = int(value.max().item())
        return (
            f"{name}: shape={tuple(value.shape)} dtype={value.dtype} "
            f"min={min_val} max={max_val}"
        )

    def _debug_inputs(self, inputs, student_inputs, ce_loss, student_logits):
        if self.debug_printed_steps >= self.debug_steps:
            return
        self.debug_printed_steps += 1

        step = self.state.global_step if self.state is not None else -1
        print(f"\n[DEBUG][step={step}] ===== Batch diagnostics =====")

        for key in sorted(student_inputs.keys()):
            print("[DEBUG]", self._safe_tensor_stats(f"student_{key}", student_inputs[key]))

        labels = student_inputs.get("labels")
        attention = student_inputs.get("attention_mask")
        if labels is not None:
            valid = labels != -100
            valid_tokens = int(valid.sum().item())
            total_tokens = labels.numel()
            print(f"[DEBUG] student_labels valid_tokens={valid_tokens}/{total_tokens}")
            if valid_tokens == 0:
                print("[DEBUG][WARN] All labels are -100 -> CE loss can become 0.")
            if attention is not None:
                attn_tokens = int(attention.sum().item())
                print(f"[DEBUG] student_attention_mask active_tokens={attn_tokens}/{attention.numel()}")

        for key in sorted(inputs.keys()):
            if key.startswith("teacher_"):
                print("[DEBUG]", self._safe_tensor_stats(key, inputs[key]))

        if isinstance(ce_loss, torch.Tensor):
            print(
                f"[DEBUG] ce_loss={float(ce_loss.detach().float().item()):.8f} "
                f"isfinite={bool(torch.isfinite(ce_loss.detach()).item())}"
            )
        print("[DEBUG]", self._safe_tensor_stats("student_logits", student_logits.detach()))
        self._debug_input_features_pattern(student_inputs)
        print("[DEBUG] ===== End diagnostics =====")

    def _debug_input_features_pattern(self, student_inputs):
        feats = student_inputs.get("input_features")
        mask = student_inputs.get("input_features_mask")
        if not isinstance(feats, torch.Tensor):
            return

        # Expect shape [B, T, D]. Inspect a few deterministic points to see
        # whether features are suspiciously identical across samples.
        if feats.dim() != 3:
            print(f"[DEBUG][WARN] Unexpected input_features ndim={feats.dim()}")
            return

        feats_cpu = feats.detach().float().cpu()
        B, T, D = feats_cpu.shape
        probe_t = sorted(set([0, max(0, T // 2), max(0, T - 1)]))
        probe_d = sorted(set([0, min(31, D - 1), min(63, D - 1), D - 1]))

        print(f"[DEBUG] input_features probes: B={B} T={T} D={D}")
        for b in range(min(B, 4)):
            row_info = []
            for t in probe_t:
                vals = [float(feats_cpu[b, t, d].item()) for d in probe_d]
                vals_txt = ", ".join(f"{v:.4f}" for v in vals)
                row_info.append(f"t={t} -> [{vals_txt}]")
            print(f"[DEBUG] sample[{b}] probes: " + " | ".join(row_info))

        # Check duplicate-like behavior using pooled vectors.
        pooled = feats_cpu.mean(dim=1)  # [B, D]
        norms = pooled.norm(dim=1, keepdim=True).clamp_min(1e-12)
        pooled_n = pooled / norms
        sim = pooled_n @ pooled_n.transpose(0, 1)
        if B >= 2:
            off_diag = sim[~torch.eye(B, dtype=torch.bool)]
            max_offdiag = float(off_diag.max().item())
            min_offdiag = float(off_diag.min().item())
            print(
                f"[DEBUG] pooled cosine similarity off-diag min={min_offdiag:.6f} "
                f"max={max_offdiag:.6f}"
            )
            # Print a small similarity table (up to 4x4) for quick eyeballing.
            n = min(B, 4)
            for i in range(n):
                sims = ", ".join(f"{float(sim[i, j].item()):.4f}" for j in range(n))
                print(f"[DEBUG] sim_row[{i}]: [{sims}]")

        # Also report effective audio-token length from mask to catch
        # suspiciously uniform audio lengths.
        if isinstance(mask, torch.Tensor) and mask.dim() == 2 and mask.shape[0] == B:
            lengths = mask.detach().long().sum(dim=1).cpu().tolist()
            short = ", ".join(str(int(x)) for x in lengths[:8])
            print(f"[DEBUG] input_features_mask lengths(first {min(B,8)}): [{short}]")

    def _debug_gradients(self, model):
        if self.debug_grad_printed_steps >= self.debug_steps:
            return

        self.debug_grad_printed_steps += 1
        step = self.state.global_step if self.state is not None else -1

        total_params_with_grad = 0
        bad_grad_params = []
        grad_norm_sq = 0.0

        for name, param in model.named_parameters():
            grad = param.grad
            if grad is None:
                continue
            total_params_with_grad += 1
            grad_fp32 = grad.detach().float()
            finite_mask = torch.isfinite(grad_fp32)
            if not bool(finite_mask.all().item()):
                finite_count = int(finite_mask.sum().item())
                bad_grad_params.append(
                    f"{name} finite={finite_count}/{grad_fp32.numel()}"
                )
                continue
            grad_norm_sq += float((grad_fp32 * grad_fp32).sum().item())

        grad_norm = math.sqrt(grad_norm_sq) if grad_norm_sq > 0.0 else 0.0
        print(
            f"[DEBUG][step={step}] grad_check params_with_grad={total_params_with_grad} "
            f"grad_norm={grad_norm:.6g} finite={len(bad_grad_params) == 0}"
        )
        if bad_grad_params:
            print("[DEBUG][WARN] Non-finite gradients detected:")
            for line in bad_grad_params[:8]:
                print(f"[DEBUG][WARN]   {line}")
            if len(bad_grad_params) > 8:
                print(f"[DEBUG][WARN]   ... and {len(bad_grad_params) - 8} more params")

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        student_inputs = {
            k.replace("student_", ""): v for k, v in inputs.items() if k.startswith("student_")
        }

        # FORCE: Unsloth resets this env var to "0" during evaluation and generate steps. 
        # We MUST force it to "1" right before the forward pass so the compiled module 
        # actually returns logits instead of EMPTY_LOGITS.
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"

        student_outputs = model(**student_inputs)
        student_logits = student_outputs.logits
        ce_loss = student_outputs.loss
        self._debug_inputs(inputs, student_inputs, ce_loss, student_logits)

        if not self.enable_kd:
            return (ce_loss, student_outputs) if return_outputs else ce_loss

        teacher_inputs = {
            k.replace("teacher_", ""): v for k, v in inputs.items() if k.startswith("teacher_")
            and k != "teacher_labels"
        }

        # --- MƯỢN MODEL LÀM TEACHER ---
        model.eval() # Chuyển sang chế độ eval (tắt dropout) để lấy target chuẩn
        with torch.no_grad():
            with model.disable_adapter(): # Tạm thời vô hiệu hóa LoRA, model trở thành Base Model gốc
                teacher_outputs = model(**teacher_inputs)
                teacher_logits = teacher_outputs.logits

        model.train() # Bật lại chế độ train

        shift_student_logits = student_logits[..., :-1, :].contiguous()
        shift_student_labels = student_inputs["labels"][..., 1:].contiguous()

        shift_teacher_logits = teacher_logits[..., :-1, :].contiguous()
        shift_teacher_labels = inputs["teacher_labels"][..., 1:].contiguous()

        student_mask = shift_student_labels != -100
        teacher_mask = shift_teacher_labels != -100

        student_valid_logits = shift_student_logits[student_mask]
        teacher_valid_logits = shift_teacher_logits[teacher_mask]

        T = self.kd_temperature
        alpha = self.kd_alpha

        if student_valid_logits.shape[0] == teacher_valid_logits.shape[0] and student_valid_logits.shape[0] > 0:
            kd_loss = F.kl_div(
                F.log_softmax(student_valid_logits / T, dim=-1),
                F.softmax(teacher_valid_logits / T, dim=-1),
                reduction="batchmean",
            ) * (T * T)
            loss = alpha * ce_loss + (1 - alpha) * kd_loss
        else:
            loss = ce_loss

        return (loss, student_outputs) if return_outputs else loss

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch=num_items_in_batch)
        self._debug_gradients(model)
        return loss

    def create_optimizer(self):
        if self.optimizer is not None:
            return self.optimizer

        lr_main = float(self.args.learning_rate)
        lr_audio = lr_main * self.audio_encoder_lr_scale
        weight_decay = float(self.args.weight_decay)

        audio_params = []
        other_params = []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "audio_tower" in name:
                audio_params.append(param)
            else:
                other_params.append(param)

        param_groups = []
        if other_params:
            param_groups.append(
                {"params": other_params, "lr": lr_main, "weight_decay": weight_decay}
            )
        if audio_params:
            param_groups.append(
                {"params": audio_params, "lr": lr_audio, "weight_decay": weight_decay}
            )

        print(
            "[KDSFTTrainer] optimizer groups: "
            f"other={len(other_params)} params @ lr={lr_main:.3e}, "
            f"audio={len(audio_params)} params @ lr={lr_audio:.3e} "
            f"(scale={self.audio_encoder_lr_scale:.4f})"
        )

        self.optimizer = torch.optim.AdamW(
            param_groups,
            betas=(self.args.adam_beta1, self.args.adam_beta2),
            eps=self.args.adam_epsilon,
        )
        return self.optimizer


def train(config: dict):
    setup_wandb_from_config(config)
    run_base = wandb_run_name_base(config)
    enable_kd = bool(config.get("enable_kd", False))

    model, processor = load_base_model(
        ModelLoadConfig(
            model_name=config["model_name"],
            dtype=config.get("dtype"),
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
            full_finetuning=config["full_finetuning"],
            cache_dir=config.get("cache_dir"),
        )
    )

    lora_pct = config.get("lora_lm_after_pct", 0)
    use_epoch_training = "num_train_epochs" in config and config["num_train_epochs"] is not None
    total_steps = config.get("max_steps", -1)
    phase1_steps = int(total_steps * (lora_pct / 100.0)) if total_steps > 0 and lora_pct > 0 else total_steps

    model = FastModel.get_peft_model(
        model,
        finetune_language_layers=True,
        finetune_vision_layers=False,
        finetune_attention_modules=False,
        finetune_mlp_modules=False,
        r=config.get("lora_r", 16),
        lora_alpha=config.get("lora_alpha", 32),
        lora_dropout=config.get("lora_dropout", 0.0),
        bias="none",
        random_state=config.get("seed", 3407),
        use_rslora=False,
        loftq_config=None,
        target_modules=config.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    trainable = unfreeze_audio_encoder(model)
    if trainable == 0:
        raise RuntimeError(
            "No parameters were unfrozen. "
            "Inspect model.named_parameters() and update key mapping."
        )

    dataset = Gemma4S2TDataset(
        csv_path=config["csv_path"],
        audio_col=config["audio_col"],
        vie_col=config["vie_col"],
        eng_col=config["eng_col"],
        max_audio_length=float(config["max_audio_length"]),
        target_sr=int(config["target_sample_rate"]),
        enable_kd=enable_kd,
    )
    eval_dataset = build_eval_dataset(config)
    eval_kw = eval_sft_kwargs(config, eval_dataset)

    sft_args = dict(
        per_device_train_batch_size=config["per_device_train_batch_size"],
        gradient_accumulation_steps=config["gradient_accumulation_steps"],
        warmup_ratio=config["warmup_ratio"],
        learning_rate=config["learning_rate"],
        logging_steps=config["logging_steps"],
        save_steps=config["save_steps"],
        save_total_limit=config["save_total_limit"],
        optim=config["optim"],
        weight_decay=config["weight_decay"],
        max_grad_norm=float(config.get("max_grad_norm", 1.0)),
        lr_scheduler_type=config["lr_scheduler_type"],
        seed=config["seed"],
        output_dir=config["output_dir"],
        report_to=config["report_to"],
        remove_unused_columns=False,
        dataset_text_field="",
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=config["max_seq_length"],
        run_name=f"{run_base}-full-encoder-lora",
        gradient_checkpointing=bool(config.get("gradient_checkpointing", False)),
        **eval_kw,
    )
    if sft_args["gradient_checkpointing"]:
        sft_args["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    if use_epoch_training:
        sft_args["num_train_epochs"] = float(config["num_train_epochs"])
    else:
        sft_args["max_steps"] = int(total_steps)

    trainer = KDSFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.tokenizer,
        data_collator=Gemma4S2TDataCollator(processor, enable_kd=enable_kd),
        enable_kd=enable_kd,
        kd_temperature=float(config.get("kd_temperature", 2.0)),
        kd_alpha=float(config.get("kd_alpha", 0.5)),
        audio_encoder_lr_scale=float(config.get("audio_encoder_lr_scale", 1.0)),
        callbacks=[PhaseControlCallback(phase1_steps)],
        debug_steps=int(config.get("debug_steps", 0)),
        args=SFTConfig(**sft_args),
    )
    trainer.train()

    out_dir = f"{config['output_dir']}/gemma4_full_audio_encoder_plus_lm_lora"
    model.save_pretrained(out_dir)
    processor.save_pretrained(out_dir)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=str,
        default=str(Path(__file__).with_name("config.yaml")),
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    train(cfg)
