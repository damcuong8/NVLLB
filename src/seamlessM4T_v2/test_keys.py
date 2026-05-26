import torch
from transformers import SeamlessM4Tv2Model

# Load the state dict
sd = torch.load('/home/uet/cuongdam/S2T/seamlessM4T_v2_muon_2/kd/checkpoint-5925/pytorch_model.bin', map_location='cpu')
model_sd = sd['model']

# Let's just print a few keys
print("Our keys:", list(model_sd.keys())[:5])

# Load base model config to check expected keys
print("Checking for prefixes...")
# Often DDP adds 'module.' or something similar.
