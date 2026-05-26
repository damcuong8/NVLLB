import torch
import os
import sys
sys.path.append("/home/uet/cuongdam/S2T/seamlessM4T_v2_muon_2")
from seamless_m4t_v2_config import SeamlessM4Tv2Config
import sys
sys.path.append("/home/uet/cuongdam/S2T/seamlessM4T_v2_muon_2")
from seamless_m4t_v2_config import SeamlessM4Tv2Config
from transformers import SeamlessM4Tv2ForSpeechToText, AutoProcessor

hf_token = os.environ.get("HF_TOKEN")
repo_id = "cuong06/seamlessm4t-v2-Bahnar-Vietnamese"
checkpoint_path = "/home/uet/cuongdam/S2T/seamlessM4T_v2_muon_2/kd/checkpoint-5925/pytorch_model.bin"
base_model_name = "facebook/seamless-m4t-v2-large"

print(f"Loading checkpoint from {checkpoint_path}...")
sd = torch.load(checkpoint_path, map_location="cpu")

if isinstance(sd, dict) and "model" in sd:
    model_sd = sd["model"]
else:
    model_sd = sd

# Check for prefixes and remove if necessary (e.g., 'model.' or 'module.')
new_sd = {}
for k, v in model_sd.items():
    if k.startswith("module."):
        k = k[7:]
    elif k.startswith("model."):
        k = k[6:]
    new_sd[k] = v

print("Loading base model architecture...")
# Initialize from local config to avoid downloading weights
config = SeamlessM4Tv2Config()
model = SeamlessM4Tv2ForSpeechToText(config)

print("Loading state dict into model...")
missing_keys, unexpected_keys = model.load_state_dict(new_sd, strict=False)
if missing_keys:
    print("Missing keys:", missing_keys[:5], "..." if len(missing_keys) > 5 else "")
if unexpected_keys:
    print("Unexpected keys:", unexpected_keys[:5], "..." if len(unexpected_keys) > 5 else "")

print("Loading processor...")
processor = AutoProcessor.from_pretrained(base_model_name)

print(f"Pushing to Hugging Face hub ({repo_id})...")
model.push_to_hub(repo_id, token=hf_token)
processor.push_to_hub(repo_id, token=hf_token)

print("Upload completed successfully!")
