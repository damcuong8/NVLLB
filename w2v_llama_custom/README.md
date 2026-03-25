# Custom S2TT Training with Meta's Wav2Vec2Llama

Custom training code for Speech-to-Text Translation using Meta's `Wav2Vec2LlamaModel` from fairseq2/omnilingual_asr.

## Features

- ✅ Clean, simple training loop (no fairseq2 recipe dependency)
- ✅ PyTorch native DataLoader and Dataset
- ✅ FSDP support for multi-GPU training (planned)
- ✅ Mixed precision training (bf16/fp16)
- ✅ Gradient accumulation
- ✅ Checkpoint management (keep last N, keep best N)
- ✅ Wandb logging
- ✅ Cosine LR schedule with warmup

## Installation

```bash
cd /home/uet/cuongdam/S2T/w2v_llama_custom
pip install -r requirements.txt
```

## Quick Start

### Single GPU Training

```bash
python train.py --config config/train_config.yaml
```

### Multi-GPU Training (DDP/FSDP)

**With DDP (DistributedDataParallel):**
```bash
# Set fsdp.enabled: false in config
torchrun --nproc_per_node=2 train.py --config config/train_config.yaml
```

**With FSDP (Fully Sharded Data Parallel):**
```bash
# Set fsdp.enabled: true in config
torchrun --nproc_per_node=2 train.py --config config/train_config.yaml
```

### Resume from Checkpoint

```bash
python train.py --config config/train_config.yaml --resume checkpoints/checkpoint_step_1000.pt
```

## Configuration

Edit `config/train_config.yaml` to customize:

- **Model**: Model card name, checkpoint path
- **Data**: Train/valid manifests, batch size, audio processing
- **Training**: Epochs, learning rate, gradient accumulation, mixed precision
- **Checkpointing**: Save frequency, keep N checkpoints
- **Logging**: Wandb, tensorboard
- **FSDP**: Multi-GPU settings (WIP)

## Project Structure

```
w2v_llama_custom/
├── config/              # Configuration files
├── data/                # Dataset and collator
├── model/               # Model loading and loss
├── training/            # Trainer, optimizer, checkpoint
├── evaluation/          # Evaluation (WIP)
├── utils/               # Logging, distributed
├── train.py             # Main entry point
└── requirements.txt     # Dependencies
```

## Training Pipeline

1. **Data Loading**: Read TSV manifest → Load audio (torchaudio) → Tokenize text
2. **Model**: Load `Wav2Vec2LlamaModel` from fairseq2 hub or checkpoint
3. **Training Loop**: Forward → Loss (CE) → Backward → Optimizer step
4. **Validation**: Compute validation loss (BLEU/beam search WIP)
5. **Checkpointing**: Save model + optimizer state every N steps

## Implementation Status

- [x] Basic training loop (single GPU)
- [x] Config system (YAML + dataclasses)
- [x] Dataset & collator (TSV manifest)
- [x] Checkpoint management (save/load, keep best/last N)
- [x] Logging (wandb + file)
- [x] **FSDP wrapper** (multi-GPU sharding)
- [x] **Beam search evaluation**
- [x] **BLEU/chrF metrics** (sacrebleu)
- [x] Distributed training (DDP/FSDP)
- [x] Mixed precision (bf16/fp16)
- [x] Gradient accumulation
- [x] Resume from checkpoint

## Testing

Run the test script to verify setup:

```bash
python test_setup.py
```

## Notes

- Uses Meta's `Wav2Vec2LlamaModel` (encoder + decoder) from omnilingual_asr
- Uses Meta's tokenizer from fairseq2
- Loss: Cross-entropy on decoder outputs (autoregressive)
- Compatible with model trained via fairseq2 recipe (can load their checkpoints)

## Contact

For issues or questions, check the code or logs in `checkpoints/train.log`.
