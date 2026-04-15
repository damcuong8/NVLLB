import argparse
from pathlib import Path
import os

from trl import SFTConfig, SFTTrainer
from transformers import TrainerCallback
from unsloth import FastModel
from unsloth.trainer import UnslothVisionDataCollator

from dataset import Gemma4S2TDataset, Gemma4S2TDataCollator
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
        if not self.phase1_done and state.global_step >= self.phase1_steps:
            for name, param in model.named_parameters():
                if "lora_" in name:
                    param.requires_grad = True
            self.phase1_done = True
            print(f"\n[PhaseControlCallback] Unfrozen LoRA parameters at step {state.global_step}")


class KDSFTTrainer(SFTTrainer):
    def __init__(self, *args, kd_temperature: float = 2.0, kd_alpha: float = 0.5, **kwargs):
        super().__init__(*args, **kwargs)
        self.kd_temperature = kd_temperature
        self.kd_alpha = kd_alpha

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        student_inputs = {
            k.replace("student_", ""): v for k, v in inputs.items() if k.startswith("student_")
        }
        teacher_inputs = {
            k.replace("teacher_", ""): v for k, v in inputs.items() if k.startswith("teacher_")
            and k != "teacher_labels"
        }

        # FORCE: Unsloth resets this env var to "0" during evaluation and generate steps. 
        # We MUST force it to "1" right before the forward pass so the compiled module 
        # actually returns logits instead of EMPTY_LOGITS.
        os.environ["UNSLOTH_RETURN_LOGITS"] = "1"
        
        with torch.no_grad():
            teacher_outputs = model(**teacher_inputs)
            teacher_logits = teacher_outputs.logits
            
        student_outputs = model(**student_inputs)
        student_logits = student_outputs.logits
        ce_loss = student_outputs.loss
        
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


def train(config: dict):
    setup_wandb_from_config(config)
    run_base = wandb_run_name_base(config)

    model, processor = load_base_model(
        ModelLoadConfig(
            model_name=config["model_name"],
            dtype=config.get("dtype"),
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
            full_finetuning=config["full_finetuning"],
        )
    )

    lora_pct = config.get("lora_lm_after_pct", 0)
    total_steps = config["max_steps"]
    phase1_steps = int(total_steps * (lora_pct / 100.0)) if lora_pct > 0 else total_steps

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
        target_sr=int(config["target_sample_rate"]),
    )
    eval_dataset = build_eval_dataset(config)
    eval_kw = eval_sft_kwargs(config, eval_dataset)

    trainer = KDSFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=eval_dataset,
        processing_class=processor.tokenizer,
        data_collator=Gemma4S2TDataCollator(processor),
        kd_temperature=float(config.get("kd_temperature", 2.0)),
        kd_alpha=float(config.get("kd_alpha", 0.5)),
        callbacks=[PhaseControlCallback(phase1_steps)],
        args=SFTConfig(
            per_device_train_batch_size=config["per_device_train_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            warmup_ratio=config["warmup_ratio"],
            max_steps=total_steps,
            learning_rate=config["learning_rate"],
            logging_steps=config["logging_steps"],
            save_steps=config["save_steps"],
            save_total_limit=config["save_total_limit"],
            optim=config["optim"],
            weight_decay=config["weight_decay"],
            lr_scheduler_type=config["lr_scheduler_type"],
            seed=config["seed"],
            output_dir=config["output_dir"],
            report_to=config["report_to"],
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=config["max_seq_length"],
            run_name=f"{run_base}-full-encoder-lora",
            **eval_kw,
        ),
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
