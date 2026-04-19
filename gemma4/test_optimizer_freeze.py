import torch
import torch.nn as nn
from transformers import Trainer, TrainingArguments, TrainerCallback
from torch.utils.data import Dataset

class DummyModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Mô phỏng encoder
        self.encoder = nn.Linear(10, 10)
        # Mô phỏng lora
        self.lora = nn.Linear(10, 10)
        
    def forward(self, input_ids, labels=None):
        x = self.encoder(input_ids)
        x = self.lora(x)
        # Giả lập loss
        loss = x.sum() if labels is not None else None
        return {"loss": loss, "logits": x}

class DummyDataset(Dataset):
    def __len__(self):
        return 100
    def __getitem__(self, i):
        return {"input_ids": torch.randn(10), "labels": torch.randn(10)}

class PhaseControlCallback(TrainerCallback):
    def __init__(self, phase1_steps):
        self.phase1_steps = phase1_steps
        self.phase1_done = False

    def on_train_begin(self, args, state, control, model, **kwargs):
        print("\n[PhaseControlCallback] on_train_begin: Đóng băng tham số LoRA")
        if self.phase1_steps > 0:
            for name, param in model.named_parameters():
                if "lora" in name:
                    param.requires_grad = False

    def on_step_begin(self, args, state, control, model, **kwargs):
        if not self.phase1_done and state.global_step >= self.phase1_steps:
            print(f"\n[PhaseControlCallback] on_step_begin: Mở băng tham số LoRA tại step {state.global_step}")
            for name, param in model.named_parameters():
                if "lora" in name:
                    param.requires_grad = True
            self.phase1_done = True

class CheckUpdateCallback(TrainerCallback):
    def __init__(self, model):
        self.prev_encoder = model.encoder.weight.clone().detach()
        self.prev_lora = model.lora.weight.clone().detach()

    def on_step_end(self, args, state, control, model, **kwargs):
        self.prev_encoder = self.prev_encoder.to(model.encoder.weight.device)
        self.prev_lora = self.prev_lora.to(model.lora.weight.device)
        
        encoder_changed = not torch.allclose(model.encoder.weight, self.prev_encoder)
        lora_changed = not torch.allclose(model.lora.weight, self.prev_lora)
        print(f"\nStep {state.global_step} - Encoder update: {encoder_changed} | LoRA update: {lora_changed}")
        
        self.prev_encoder = model.encoder.weight.clone().detach()
        self.prev_lora = model.lora.weight.clone().detach()

def main():
    model = DummyModel()
    dataset = DummyDataset()
    
    args = TrainingArguments(
        output_dir="./tmp_test",
        max_steps=10,
        per_device_train_batch_size=2,
        learning_rate=0.1,
        logging_steps=1,
        report_to="none"
    )
    
    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=dataset,
        callbacks=[PhaseControlCallback(phase1_steps=5), CheckUpdateCallback(model)]
    )
    
    print("1. Trước khi gọi trainer.train(), optimizer là:", trainer.optimizer)
    
    trainer.train()
    
    print("\n2. Sau khi train, kiểm tra số lượng parameter groups trong optimizer:", len(trainer.optimizer.param_groups))
    
    # Kiểm tra xem lora có nằm trong optimizer param groups không
    opt_params = set()
    for group in trainer.optimizer.param_groups:
        for p in group['params']:
            opt_params.add(p)
            
    lora_in_opt = False
    for p in model.lora.parameters():
        if p in opt_params:
            lora_in_opt = True
    print("3. Tham số LoRA có nằm trong optimizer để được update không?", lora_in_opt)

if __name__ == "__main__":
    main()