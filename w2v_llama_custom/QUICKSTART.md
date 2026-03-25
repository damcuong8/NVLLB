# Quick Start Guide

## Step 1: Verify Setup

```bash
cd /home/uet/cuongdam/S2T/w2v_llama_custom
python test_setup.py
```

Expected output: All tests pass ✓

---

## Step 2: Adjust Config (Optional)

Edit `config/train_config.yaml`:

### For Testing (Fast iteration):
```yaml
data:
  batch_size: 2             # Small batch for testing
  
training:
  num_epochs: 1             # Just 1 epoch
  validate_every_n_steps: 50  # Frequent validation
  log_every_n_steps: 5
  
  wandb:
    enabled: false          # Disable wandb for testing
```

### For Full Training (Production):
```yaml
data:
  batch_size: 4             # Or 8 if memory allows
  
training:
  num_epochs: 10
  gradient_accumulation_steps: 8  # Effective batch = 4 * 8 = 32
  validate_every_n_steps: 200
  
  wandb:
    enabled: true
    project: "s2tt-bahnar-custom"
```

### For Multi-GPU with FSDP:
```yaml
fsdp:
  enabled: true
  sharding_strategy: "FULL_SHARD"  # Or "SHARD_GRAD_OP" for less sharding
  mixed_precision: true
  auto_wrap_policy: "transformer_layer"  # Wrap encoder/decoder layers
```

---

## Step 3: Run Training

### Single GPU:
```bash
python train.py --config config/train_config.yaml
```

### 2 GPUs (DDP):
```yaml
# In config: fsdp.enabled: false
```
```bash
torchrun --nproc_per_node=2 train.py --config config/train_config.yaml
```

### 2 GPUs (FSDP):
```yaml
# In config: fsdp.enabled: true
```
```bash
torchrun --nproc_per_node=2 train.py --config config/train_config.yaml
```

---

## Step 4: Monitor Training

### Check logs:
```bash
tail -f checkpoints/train.log
```

### Check wandb (if enabled):
Go to: https://wandb.ai/YOUR_USERNAME/s2tt-bahnar-custom

### Check checkpoints:
```bash
ls -lh checkpoints/
```

Files:
- `checkpoint_step_200.pt` - Regular checkpoint
- `checkpoint_step_400.pt` - ...
- `checkpoint_latest.pt` - Symlink to latest (for easy resume)

---

## Step 5: Resume Training

If training was interrupted:

```bash
python train.py \
  --config config/train_config.yaml \
  --resume checkpoints/checkpoint_latest.pt
```

Or resume from specific step:
```bash
python train.py \
  --config config/train_config.yaml \
  --resume checkpoints/checkpoint_step_1000.pt
```

---

## Common Issues

### 1. Out of Memory (OOM)

**Solutions:**
- Reduce `batch_size` (e.g., 4 → 2)
- Increase `gradient_accumulation_steps` (e.g., 8 → 16)
- Enable FSDP with `cpu_offload: true`
- Reduce `max_audio_len` (e.g., 800000 → 400000)

### 2. Model not found

**Error:** `Model card 'omniASR_LLM_300M_v2' not found`

**Solution:**
- Set `FAIRSEQ2_CACHE` env var to location of model cards
- Or use `model.load_from_checkpoint` to load from local path

### 3. Data loading error

**Error:** `FileNotFoundError: manifest not found`

**Solution:**
- Check paths in config: `data.train_manifest` and `data.valid_manifest`
- Ensure manifest TSV files exist

### 4. Beam search fails during validation

**Effect:** No BLEU computed (only loss)

**Workaround:** This is non-critical. Loss-only validation still works. BLEU will show 0.0.

---

## Performance Tips

### Maximize Throughput:

1. **Batch size**: Use largest that fits in memory
2. **Num workers**: Set `data.num_workers: 4-8`
3. **Mixed precision**: Use `bf16` (better than `fp16` for stability)
4. **FSDP**: Enable for multi-GPU to reduce memory per GPU
5. **Gradient accumulation**: Use to simulate larger batches

### Typical Training Speed (2x RTX A6000, 48GB each):

- **Single GPU + bf16**: ~1-2 batches/sec (batch_size=4)
- **2 GPU FSDP + bf16**: ~3-4 batches/sec (batch_size=4 per GPU)

---

## Next Steps

After training completes:

1. **Check best checkpoint**: Look in `checkpoints/` for highest BLEU
2. **Evaluate on test set**: (TODO: add `evaluate.py` script)
3. **Run inference**: (TODO: add `inference.py` script)

---

## Differences from fairseq2 Recipe

| Feature | fairseq2 recipe | w2v_llama_custom |
|---------|-----------------|-------------------|
| Config | fairseq2 config system | Simple YAML |
| Data | DataPipelineBuilder | PyTorch Dataset/DataLoader |
| Loop | TrainRecipe | Custom Trainer class |
| FSDP | fairseq2 wrapper | torch.distributed.fsdp |
| Complexity | High (many abstractions) | Low (direct PyTorch) |

**Advantage of custom code:**
- Easier to debug
- Easier to customize
- Clearer control flow
- Still uses same model (from Meta)
