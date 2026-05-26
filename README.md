# S2T — Speech-to-text & related experiments

Monorepo for **low-resource speech-to-text** and auxiliary tooling, centered on **Meta SeamlessM4T v2** fine-tuning and **Gemma**-based experiments. Datasets and alignment assets for **Bahnar ↔ Vietnamese / English** live under `Bahnar_data/`.

## Layout

| Path | Role |
|------|------|
| [`seamlessM4T_v2/`](seamlessM4T_v2/) | Main training stack: curriculum stages, KD (DKD/DTKD), checkpoints, FSDP helpers. Entry points: `train_single.py`, `train_dist.py`. |
| [`seamlessM4T_v2_muon/`](seamlessM4T_v2_muon/) | Variant tree (e.g. Muon optimizer experiments); same overall ideas, separate defaults and scripts. |
| [`gemma4/`](gemma4/) | Gemma 4 multimodal / encoder-focused training (`config.yaml`, `train_full_encoder.py`, `train_lora.py`). |
| [`Bahnar_data/`](Bahnar_data/) | Data manifests, splits, alignment pipelines. See [`Bahnar_data/README.md`](Bahnar_data/README.md). |
| [`w2v_llama_custom/`](w2v_llama_custom/) | Wav2Vec + LLaMA-style custom experiments (separate README inside). |
| [`w2v_llama/`](w2v_llama/) | Related wav2vec + LLM assets. |
| [`data_aug/`](data_aug/) | Data augmentation utilities. |

Large artifacts (HF snapshots, checkpoints, wandb) are usually **gitignored**; keep them outside the repo or under ignored paths such as `hf_models/`, `output/`, `gemma4/hf_models/`.

## Requirements

- **Python** 3.10+ (project often uses 3.12 with CUDA).
- **PyTorch** with GPU support, **Transformers**, **Accelerate**, audio stack (`librosa`, `soundfile`, …).
- Optional: **`WANDB_API_KEY`**, **`HF_TOKEN`** for logging and gated downloads.

A frozen pip snapshot for the main Seamless stack lives at [`seamlessM4T_v2/requirements.txt`](seamlessM4T_v2/requirements.txt). Install from that directory if you want a close match to the reference environment:

```bash
cd seamlessM4T_v2
pip install -r requirements.txt
```

## SeamlessM4T v2 — quick start

1. Point **`TrainingConfig`** (in [`seamlessM4T_v2/configs.py`](seamlessM4T_v2/configs.py)) at your local HF snapshot or set `hf_repo_id` / `model_name_or_path` as needed.
2. Set CSV paths, columns, and curriculum / KD flags in the same dataclass or override them via YAML.
3. Place secrets in a **local** env file (e.g. `seamlessM4T_v2/key.env` — do not commit); scripts load it where applicable.

**Single GPU:**

```bash
cd seamlessM4T_v2
python train_single.py
# or
python train_single.py --config /path/to/training.yaml
```

**Distributed** (multi-GPU): use `train_dist.py` with your launcher (`torchrun`, etc.) following the script’s expectations.

Key modules:

- **`configs.py`** — `TrainingConfig` (hyperparameters, FSDP, KD, attention-residual gate init `attn_res_mix_gate_logit_init`, …).
- **`model_utils.py`** — load student / teacher from HF; merges training overrides into `SeamlessM4Tv2Config`.
- **`trainer.py`** — `CurriculumTrainer` loop.
- **`seamlessm4t_v2_attnres.py`** — model with optional attention-residual blocks (sigmoid mix gate on cached vs partial stream).

## Gemma 4 branch

```bash
cd gemma4
# Edit config.yaml (paths, batch size, max_steps, cache_dir, …)
python train_full_encoder.py
# or LoRA path:
python train_lora.py
```

## Data

Pipeline and folder semantics for Bahnar corpora are documented in **`Bahnar_data/README.md`**. Training CSVs are expected to reference audio paths and text columns configured in `TrainingConfig` / `gemma4/config.yaml`.

## Contributing / git hygiene

- Prefer **small, focused commits** (model vs data vs Gemma vs ignore rules).
- Avoid committing **`key.env`**, API keys, or full model checkpoints.

## License

Model weights follow their respective licenses (e.g. SeamlessM4T, Gemma). Code in this repository is research / internal unless stated otherwise in individual subfolders.
