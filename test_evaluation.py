#!/usr/bin/env python3
"""
Standalone script to test evaluation on a trained model checkpoint.

Usage:
    python test_evaluation.py path/to/checkpoint.pt --test_csv Test_S2T_Bahnar/oneway_test.csv
"""

import argparse
import json
import os

import torch
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from configs import TrainingConfig
from model_utils import create_model
from evaluation import Evaluator
from speech2text_model import SeamlessM4Tv2ForSpeechToTextTrain_Pivot
from safetensors.torch import safe_open


def _validate_local_model_dir(model_dir: str):
    index_path = os.path.join(model_dir, "model.safetensors.index.json")
    if not os.path.isfile(index_path):
        print(f"[DEBUG] No index file found at {index_path} — skipping shard validation")
        return

    try:
        with open(index_path, "r", encoding="utf-8") as f:
            index_data = json.load(f)
    except Exception as e:
        print(f"[DEBUG] Failed to read index file {index_path}: {e}")
        return

    shard_files = sorted(set(index_data.get("weight_map", {}).values()))
    if not shard_files:
        print(f"[DEBUG] No shard entries found in index file {index_path}")
        return

    missing = []
    corrupted = []

    for shard in shard_files:
        shard_path = os.path.join(model_dir, shard)
        if not os.path.isfile(shard_path):
            missing.append(shard)
            continue

        try:
            with safe_open(shard_path, framework="pt") as f:
                _ = list(f.keys())
        except Exception as e:
            corrupted.append((shard, str(e)))

    if missing:
        print("[DEBUG] Missing shard files:")
        for shard in missing:
            print(f"  - {shard}")
    else:
        print("[DEBUG] All shard files listed in index are present")

    if corrupted:
        print("[DEBUG] Shards that failed to open:")
        for shard, error in corrupted:
            print(f"  - {shard}: {error}")
    else:
        print("[DEBUG] All shard files opened successfully")


def main():
    parser = argparse.ArgumentParser(description="Test evaluation on Speech-to-Text model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to local PyTorch checkpoint (.bin/.pt/.safetensors)",
    )

    parser.add_argument("--test_csv", type=str, default="Test_S2T_Bahnar/test_eng/audiotest.csv", help="Path to test CSV")
    parser.add_argument("--audio_col", type=str, default="audio", help="Column name for audio files")
    parser.add_argument("--beam_size", type=int, default=1, help="Beam size for beam search")
    parser.add_argument("--max_samples", type=int, default=1, help="Maximum samples to evaluate (None for all)")
    parser.add_argument("--batch_size", type=int, default=1, help="Batch size (typically 1 for beam search)")
    args = parser.parse_args()
    
    # Load config
    config = TrainingConfig()
    

    if args.checkpoint is not None:
        print(f"Loading model from local directory via --checkpoint: {args.checkpoint}")
        _validate_local_model_dir(args.checkpoint)
        model = SeamlessM4Tv2ForSpeechToTextTrain_Pivot.from_pretrained(
            args.checkpoint,
            low_cpu_mem_usage=False,
            local_files_only=True,
        )
        model_config = model.config
        config.model_name_or_path = args.checkpoint
        config.hf_repo_id = args.checkpoint
    else:

        print(f"Loading model origin from HuggingFace")

        # Create model structure and base weights
        model, model_config = create_model(config)

    model = model.cuda()
    model.eval()

    print("✓ Model loaded successfully")
    
    # Create processor and feature extractor

    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )
    
    # Create evaluator
    evaluator = Evaluator(
        model=model,
        processor=processor,
        feature_extractor=feature_extractor,
        config=config,
        rank=0,
    )
    
    print(f"Running evaluation on: {args.test_csv}")
    print(f"Beam size: {args.beam_size}")
    if args.max_samples:
        print(f"Max samples: {args.max_samples}")
    
    # Run evaluation
    bleu_scores = evaluator.evaluate(
        eval_dataset_path=args.test_csv,
        audio_col=args.audio_col,
        vi_col="Tiếng Việt",
        en_col="Tiếng Anh",
        batch_size=args.batch_size,
        beam_size=args.beam_size,
        max_samples=args.max_samples,
        stage="test",
        global_step=0,
    )
    
    print("\n" + "="*70)
    print("EVALUATION RESULTS")
    print("="*70)
    for metric, score in bleu_scores.items():
        print(f"{metric.upper()}: {score*100:.2f}")
    print("="*70)


if __name__ == "__main__":
    main()

