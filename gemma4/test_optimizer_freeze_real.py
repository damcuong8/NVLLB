import unsloth
from unsloth import FastModel
import torch
from transformers import TrainerCallback, TrainingArguments
from train_full_encoder import unfreeze_audio_encoder, PhaseControlCallback, KDSFTTrainer
from model import load_base_model, ModelLoadConfig
from dataset import Gemma4S2TDataset, Gemma4S2TDataCollator
from train_utils import load_config
import os

class CheckUpdateCallback(TrainerCallback):
    def __init__(self, model):
        self.encoder_param = None
        self.lora_param = None
        
        # Lấy 1 tham số của audio encoder để check
        for name, param in model.named_parameters():
            if "audio_tower" in name and param.requires_grad:
                self.encoder_param = param
                break
                
        # Lấy 1 tham số của lora để check        
        for name, param in model.named_parameters():
            if "lora" in name:
                self.lora_param = param
                break
                
        self.prev_encoder = self.encoder_param.clone().detach() if self.encoder_param is not None else None
        self.prev_lora = self.lora_param.clone().detach() if self.lora_param is not None else None

    def on_step_end(self, args, state, control, model, **kwargs):
        if self.prev_encoder is not None:
            self.prev_encoder = self.prev_encoder.to(self.encoder_param.device)
            encoder_changed = not torch.allclose(self.encoder_param, self.prev_encoder)
            self.prev_encoder = self.encoder_param.clone().detach()
        else:
            encoder_changed = False
            
        if self.prev_lora is not None:
            self.prev_lora = self.prev_lora.to(self.lora_param.device)
            lora_changed = not torch.allclose(self.lora_param, self.prev_lora)
            self.prev_lora = self.lora_param.clone().detach()
        else:
            lora_changed = False
            
        print(f"\nStep {state.global_step} - Encoder update: {encoder_changed} | LoRA update: {lora_changed}")

def test_train():
    config = load_config("config.yaml")
    
    # Ghi đè để test chạy thật nhanh (chỉ 4 bước, phase 1 kết thúc ở bước 2)
    config["max_steps"] = 4
    config["per_device_train_batch_size"] = 1
    config["gradient_accumulation_steps"] = 1
    config["lora_lm_after_pct"] = 50 
    
    print("Đang tải model (dùng 4bit cho test nhanh)...")
    dtype_str = config.get("dtype")
    dtype = torch.bfloat16 if dtype_str == "bfloat16" else (torch.float16 if dtype_str == "float16" else None)
    
    model, processor = load_base_model(
        ModelLoadConfig(
            model_name=config["model_name"],
            dtype=dtype,
            max_seq_length=config["max_seq_length"],
            load_in_4bit=config["load_in_4bit"],
            full_finetuning=False,
        )
    )

    print("Đang thêm LoRA bằng FastModel.get_peft_model...")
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
        use_rslora=False,
        loftq_config=None,
        target_modules=config.get(
            "lora_target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        ),
    )

    print("Mở băng tham số audio encoder...")
    unfreeze_audio_encoder(model)

    print("Chuẩn bị dummy dataset...")
    # Dùng eval set để test và lấy đúng 10 dòng đầu cho nhẹ
    dataset = Gemma4S2TDataset(
        csv_path=config["eval_csv_path"],
        audio_col=config["audio_col"],
        vie_col=config["vie_col"],
        eng_col=config["eng_col"],
        target_sr=int(config["target_sample_rate"]),
    )
    dataset.df = dataset.df.head(10)
    
    # Mock hàm load_audio để không cần tải file thực tế
    import numpy as np
    dataset._load_audio = lambda path: np.zeros((16000 * 2), dtype=np.float32)

    # Tính lại phase1_steps
    phase1_steps = int(config["max_steps"] * (config["lora_lm_after_pct"] / 100.0))

    from trl import SFTConfig
    trainer = KDSFTTrainer(
        model=model,
        train_dataset=dataset,
        eval_dataset=None,
        processing_class=processor.tokenizer,
        data_collator=Gemma4S2TDataCollator(processor),
        kd_temperature=float(config.get("kd_temperature", 2.0)),
        kd_alpha=float(config.get("kd_alpha", 0.5)),
        callbacks=[PhaseControlCallback(phase1_steps), CheckUpdateCallback(model)],
        args=SFTConfig(
            per_device_train_batch_size=config["per_device_train_batch_size"],
            gradient_accumulation_steps=config["gradient_accumulation_steps"],
            max_steps=config["max_steps"],
            learning_rate=config["learning_rate"],
            logging_steps=1,
            output_dir="./tmp_test_real",
            report_to="none",
            remove_unused_columns=False,
            dataset_text_field="",
            dataset_kwargs={"skip_prepare_dataset": True},
            max_length=config["max_seq_length"],
        ),
    )

    print("1. Trước khi gọi trainer.train(), optimizer là:", trainer.optimizer)
    
    trainer.train()
    
    print("\n2. Sau khi train, kiểm tra số lượng parameter groups trong optimizer:", len(trainer.optimizer.param_groups))
    
    opt_params = set()
    for group in trainer.optimizer.param_groups:
        for p in group['params']:
            opt_params.add(p)
            
    lora_in_opt = False
    for name, p in model.named_parameters():
        if "lora" in name and p in opt_params:
            lora_in_opt = True
            break
            
    print("3. Tham số LoRA có nằm trong optimizer để được update không?", lora_in_opt)

if __name__ == "__main__":
    test_train()