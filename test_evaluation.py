#!/usr/bin/env python3
"""
Standalone script to test evaluation on a trained model checkpoint.

Usage:
    python test_evaluation.py path/to/checkpoint.pt --test_csv Test_S2T_Bahnar/oneway_test.csv
"""

import argparse
import json
import os
from collections import defaultdict

import torch
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from configs import TrainingConfig
from model_utils import load_pretrained_model
from evaluation import Evaluator
from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText
from checkpoint_utils import load_checkpoint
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


def print_state_dict_summary(checkpoint_state_dict, model_state_dict=None):
    """
    Print a comprehensive summary of checkpoint state dict.
    
    Args:
        checkpoint_state_dict: State dict from checkpoint
        model_state_dict: Optional model state dict for comparison
    """
    print("\n" + "="*80)
    print("📊 CHECKPOINT STATE DICT SUMMARY")
    print("="*80)
    
    # Group keys by component
    def group_keys(keys):
        groups = defaultdict(list)
        for key in sorted(keys):
            if "." in key:
                component = key.split(".")[0]
            else:
                component = "root"
            groups[component].append(key)
        return groups
    
    checkpoint_keys = set(checkpoint_state_dict.keys())
    checkpoint_groups = group_keys(checkpoint_keys)
    
    # Calculate total parameters and size
    total_params = 0
    total_size_mb = 0
    component_stats = {}
    
    for component, keys in checkpoint_groups.items():
        component_params = 0
        component_size = 0
        for key in keys:
            tensor = checkpoint_state_dict[key]
            if isinstance(tensor, torch.Tensor):
                num_params = tensor.numel()
                size_bytes = tensor.numel() * tensor.element_size()
                component_params += num_params
                component_size += size_bytes
                total_params += num_params
                total_size_mb += size_bytes / (1024**2)
        component_stats[component] = {
            "keys": len(keys),
            "params": component_params,
            "size_mb": component_size / (1024**2)
        }
    
    # Print checkpoint info
    print(f"\n📦 Checkpoint Info:")
    print(f"   Total keys: {len(checkpoint_keys)}")
    print(f"   Total parameters: {total_params:,} ({total_params/1e6:.2f}M)")
    print(f"   Total size: {total_size_mb:.2f} MB")
    
    # Print component breakdown
    print(f"\n🔧 Components:")
    for component in sorted(component_stats.keys()):
        stats = component_stats[component]
        print(f"   [{component}]")
        print(f"      Keys: {stats['keys']}")
        print(f"      Parameters: {stats['params']:,} ({stats['params']/1e6:.2f}M)")
        print(f"      Size: {stats['size_mb']:.2f} MB")
    
    # Check for important components
    important_components = ["speech_encoder", "text_decoder", "lm_head"]
    print(f"\n✅ Important Components Check:")
    for comp in important_components:
        if comp in checkpoint_groups:
            print(f"   ✓ {comp}: {len(checkpoint_groups[comp])} keys")
        else:
            print(f"   ✗ {comp}: NOT FOUND")
    
    # Check for text_encoder (should not exist in SpeechToText model)
    if "text_encoder" in checkpoint_groups:
        print(f"\n⚠️  WARNING: text_encoder found in checkpoint (unexpected for SpeechToText model)")
        print(f"   Keys: {len(checkpoint_groups['text_encoder'])}")
    else:
        print(f"\n✓ No text_encoder (expected for SpeechToText model)")
    
    # Compare with model state dict if provided
    if model_state_dict is not None:
        model_keys = set(model_state_dict.keys())
        missing_keys = model_keys - checkpoint_keys
        unexpected_keys = checkpoint_keys - model_keys
        
        # Check for shape mismatches
        matched_keys = checkpoint_keys & model_keys
        shape_mismatches = []
        for key in matched_keys:
            ckpt_shape = checkpoint_state_dict[key].shape if isinstance(checkpoint_state_dict[key], torch.Tensor) else None
            model_shape = model_state_dict[key].shape if isinstance(model_state_dict[key], torch.Tensor) else None
            if ckpt_shape != model_shape:
                shape_mismatches.append((key, ckpt_shape, model_shape))
        
        print(f"\n🔍 Comparison with Model State Dict:")
        print(f"   Model keys: {len(model_keys)}")
        print(f"   Matched keys: {len(matched_keys)}")
        print(f"   Missing keys: {len(missing_keys)}")
        print(f"   Unexpected keys: {len(unexpected_keys)}")
        print(f"   Shape mismatches: {len(shape_mismatches)}")
        
        if missing_keys:
            ignored_keys = getattr(SeamlessM4Tv2ForSpeechToText, "_keys_to_ignore_on_load_missing", [])
            actual_missing = [k for k in missing_keys if not any(k.startswith(prefix) for prefix in ignored_keys)]
            if actual_missing:
                print(f"\n   ⚠️  Missing keys (not in ignore list): {len(actual_missing)}")
                missing_groups = group_keys(actual_missing)
                for component, keys in sorted(missing_groups.items()):
                    print(f"      [{component}]: {len(keys)} keys")
                    for key in keys[:3]:
                        print(f"         - {key}")
                    if len(keys) > 3:
                        print(f"         ... and {len(keys) - 3} more")
            if len(actual_missing) < len(missing_keys):
                ignored_count = len(missing_keys) - len(actual_missing)
                print(f"   ℹ️  {ignored_count} missing keys are in ignore list (expected)")
        
        if unexpected_keys:
            print(f"\n   ⚠️  Unexpected keys: {len(unexpected_keys)}")
            unexpected_groups = group_keys(unexpected_keys)
            for component, keys in sorted(unexpected_groups.items()):
                print(f"      [{component}]: {len(keys)} keys")
                for key in keys[:3]:
                    print(f"         - {key}")
                if len(keys) > 3:
                    print(f"         ... and {len(keys) - 3} more")
        
        if shape_mismatches:
            print(f"\n   ❌ Shape mismatches: {len(shape_mismatches)}")
            for key, ckpt_shape, model_shape in shape_mismatches[:5]:
                print(f"      - {key}: checkpoint {ckpt_shape} vs model {model_shape}")
            if len(shape_mismatches) > 5:
                print(f"      ... and {len(shape_mismatches) - 5} more")
    
    # Check for tied weights
    tied_weights = getattr(SeamlessM4Tv2ForSpeechToText, "_tied_weights_keys", [])
    if tied_weights:
        print(f"\n🔗 Tied Weights:")
        for key in tied_weights:
            if key in checkpoint_keys:
                print(f"   ✓ {key}")
            else:
                print(f"   ✗ {key} (missing)")
    
    print("="*80 + "\n")


def compare_model_params_before_after(model_state_dict_before, model_state_dict_after, checkpoint_state_dict=None):
    """
    Compare model parameters before and after loading checkpoint.
    
    Args:
        model_state_dict_before: Model state dict before loading checkpoint
        model_state_dict_after: Model state dict after loading checkpoint
        checkpoint_state_dict: Optional checkpoint state dict for reference
    """
    print("\n" + "="*80)
    print("🔄 MODEL PARAMETERS COMPARISON (Before vs After Loading Checkpoint)")
    print("="*80)
    
    keys_before = set(model_state_dict_before.keys())
    keys_after = set(model_state_dict_after.keys())
    
    # Check if keys changed
    if keys_before != keys_after:
        print(f"\n⚠️  WARNING: Model keys changed after loading checkpoint!")
        print(f"   Keys before: {len(keys_before)}")
        print(f"   Keys after: {len(keys_after)}")
        if keys_before - keys_after:
            print(f"   Lost keys: {len(keys_before - keys_after)}")
            for key in list(keys_before - keys_after)[:5]:
                print(f"      - {key}")
        if keys_after - keys_before:
            print(f"   New keys: {len(keys_after - keys_before)}")
            for key in list(keys_after - keys_before)[:5]:
                print(f"      - {key}")
    else:
        print(f"\n✓ Model keys unchanged: {len(keys_before)} keys")
    
    # Compare parameter values
    common_keys = keys_before & keys_after
    unchanged_params = []
    changed_params = []
    shape_mismatches = []
    
    print(f"\n📊 Parameter Value Comparison:")
    print(f"   Common keys: {len(common_keys)}")
    
    for key in sorted(common_keys):
        tensor_before = model_state_dict_before[key]
        tensor_after = model_state_dict_after[key]
        
        # Check shape
        if tensor_before.shape != tensor_after.shape:
            shape_mismatches.append((key, tensor_before.shape, tensor_after.shape))
            continue
        
        # Check if values are identical
        if torch.equal(tensor_before, tensor_after):
            unchanged_params.append(key)
        else:
            # Calculate difference statistics
            diff = tensor_before - tensor_after
            max_diff = torch.abs(diff).max().item()
            mean_diff = torch.abs(diff).mean().item()
            changed_params.append((key, max_diff, mean_diff, tensor_before.shape))
    
    # Report unchanged parameters
    if unchanged_params:
        print(f"\n   ✓ Unchanged parameters: {len(unchanged_params)}")
        if len(unchanged_params) <= 10:
            for key in unchanged_params:
                shape = model_state_dict_before[key].shape
                print(f"      - {key} {shape}")
        else:
            for key in unchanged_params[:5]:
                shape = model_state_dict_before[key].shape
                print(f"      - {key} {shape}")
            print(f"      ... and {len(unchanged_params) - 5} more")
    
    # Report changed parameters
    if changed_params:
        print(f"\n   ⚠️  Changed parameters: {len(changed_params)}")
        # Sort by max difference
        changed_params.sort(key=lambda x: x[1], reverse=True)
        
        print(f"\n   Top 10 parameters with largest changes:")
        for i, (key, max_diff, mean_diff, shape) in enumerate(changed_params[:100], 1):
            print(f"      {i}. {key} {shape}")
            print(f"         Max diff: {max_diff:.6e}, Mean diff: {mean_diff:.6e}")
        
        # Calculate statistics
        max_diffs = [x[1] for x in changed_params]
        mean_diffs = [x[2] for x in changed_params]
        print(f"\n   Change statistics:")
        print(f"      Max difference: {max(max_diffs):.6e}")
        print(f"      Mean max difference: {sum(max_diffs)/len(max_diffs):.6e}")
        print(f"      Mean difference: {sum(mean_diffs)/len(mean_diffs):.6e}")
    else:
        print(f"\n   ⚠️  WARNING: No parameters changed! This might indicate:")
        print(f"      - Checkpoint was not loaded correctly")
        print(f"      - Model was already initialized with checkpoint weights")
        print(f"      - All parameters are tied weights")
    
    # Report shape mismatches
    if shape_mismatches:
        print(f"\n   ❌ Shape mismatches: {len(shape_mismatches)}")
        for key, shape_before, shape_after in shape_mismatches[:5]:
            print(f"      - {key}: {shape_before} -> {shape_after}")
        if len(shape_mismatches) > 5:
            print(f"      ... and {len(shape_mismatches) - 5} more")
    
    # Compare with checkpoint if provided
    if checkpoint_state_dict is not None:
        print(f"\n🔍 Comparison with Checkpoint State Dict:")
        checkpoint_keys = set(checkpoint_state_dict.keys())
        
        # Check which checkpoint keys were loaded
        loaded_from_checkpoint = checkpoint_keys & keys_after
        not_loaded_from_checkpoint = checkpoint_keys - keys_after
        
        print(f"   Checkpoint keys: {len(checkpoint_keys)}")
        print(f"   Loaded from checkpoint: {len(loaded_from_checkpoint)}")
        print(f"   Not loaded (missing in model): {len(not_loaded_from_checkpoint)}")
        
        if not_loaded_from_checkpoint:
            print(f"\n   ⚠️  Checkpoint keys not loaded into model: {len(not_loaded_from_checkpoint)}")
            for key in list(not_loaded_from_checkpoint)[:5]:
                shape = checkpoint_state_dict[key].shape if isinstance(checkpoint_state_dict[key], torch.Tensor) else "?"
                print(f"      - {key} {shape}")
            if len(not_loaded_from_checkpoint) > 5:
                print(f"      ... and {len(not_loaded_from_checkpoint) - 5} more")
        
        # Check if loaded values match checkpoint
        matching_values = []
        mismatching_values = []
        for key in loaded_from_checkpoint:
            if key in model_state_dict_after and key in checkpoint_state_dict:
                model_tensor = model_state_dict_after[key]
                checkpoint_tensor = checkpoint_state_dict[key]
                if isinstance(model_tensor, torch.Tensor) and isinstance(checkpoint_tensor, torch.Tensor):
                    if model_tensor.shape == checkpoint_tensor.shape:
                        if torch.equal(model_tensor, checkpoint_tensor):
                            matching_values.append(key)
                        else:
                            diff = torch.abs(model_tensor - checkpoint_tensor).max().item()
                            mismatching_values.append((key, diff))
        
        print(f"\n   Value matching with checkpoint:")
        print(f"      ✓ Matching values: {len(matching_values)}")
        if mismatching_values:
            print(f"      ⚠️  Mismatching values: {len(mismatching_values)}")
            for key, max_diff in mismatching_values[:5]:
                print(f"         - {key}: max diff = {max_diff:.6e}")
            if len(mismatching_values) > 5:
                print(f"         ... and {len(mismatching_values) - 5} more")
    
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Test evaluation on Speech-to-Text model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="output/checkpoints/checkpoint-1834",
        help="Path to local PyTorch checkpoint (.bin/.pt/.safetensors)",
    )

    parser.add_argument("--test_csv", type=str, default="Test_S2T_Bahnar/oneway_test.csv", help="Path to test CSV")
    parser.add_argument("--audio_col", type=str, default="Audio_path", help="Column name for audio files")
    parser.add_argument("--beam_size", type=int, default=5, help="Beam size for beam search")
    parser.add_argument("--max_samples", type=int, default=4, help="Maximum samples to evaluate (None for all)")
    parser.add_argument("--batch_size", type=int, default=2, help="Batch size (typically 1 for beam search)")
    args = parser.parse_args()
    
    # Load config
    config = TrainingConfig()
    

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
        
        print(f"Loading model from checkpoint: {checkpoint_path}")
        
        # First, load base model from pretrained weights
        print("  Step 1: Loading base model from pretrained weights...")
        model, model_config, _ = load_pretrained_model(config)
        
        # Then, load checkpoint state dict
        print("  Step 2: Loading checkpoint state dict...")
        # Determine checkpoint file path
        if os.path.isdir(checkpoint_path):
            checkpoint_file = os.path.join(checkpoint_path, "pytorch_model.bin")
        else:
            checkpoint_file = checkpoint_path
        
        if not os.path.exists(checkpoint_file):
            print(f"Checkpoint file not found: {checkpoint_file}")
        
        else:
            # Load checkpoint
            checkpoint = torch.load(checkpoint_file, map_location="cpu")
            
            # Extract model state dict (checkpoint may be wrapped in "model" key)
            if "model" in checkpoint:
                state_dict_full = checkpoint["model"]
                print(f"  ✓ Found checkpoint with 'model' key wrapper ({len(state_dict_full)} parameters)")
            else:
                # Assume checkpoint is direct state dict (HuggingFace format)
                state_dict_full = checkpoint
                print(f"  ✓ Found checkpoint in HuggingFace format ({len(state_dict_full)} parameters)")
            
            # Filter to only load speech_encoder keys (for Stage A checkpoints)
            # This ensures text_decoder and lm_head keep their pretrained weights
            state_dict = {k: v for k, v in state_dict_full.items() if k.startswith("speech_encoder.")}
            
            if len(state_dict) < len(state_dict_full):
                removed_count = len(state_dict_full) - len(state_dict)
                print(f"  ℹ️  Filtered checkpoint: Only loading speech_encoder keys ({len(state_dict)} keys)")
                print(f"  ℹ️  Excluded {removed_count} keys (text_decoder, lm_head, etc.) - will keep pretrained weights")
            else:
                print(f"  ℹ️  Loading all {len(state_dict)} keys from checkpoint")
            
            # Get model state dict BEFORE loading checkpoint (for comparison)
            print("\n  Step 2.1: Capturing model state BEFORE loading checkpoint...")
            model_state_dict_before = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                                      for k, v in model.state_dict().items()}
            
            # Load state dict into model (only speech_encoder keys)
            print("  Step 2.2: Loading checkpoint state dict into model (speech_encoder only)...")
            missing_keys, unexpected_keys = model.load_state_dict(state_dict, strict=False)
            
            if missing_keys:
                # Filter out expected missing keys (text_decoder, lm_head)
                expected_missing = [k for k in missing_keys if k.startswith("text_decoder.") or k.startswith("lm_head.")]
                unexpected_missing = [k for k in missing_keys if k not in expected_missing]
                
                if expected_missing:
                    print(f"  ✓ Expected missing keys: {len(expected_missing)} (text_decoder, lm_head - will keep pretrained weights)")
                
                if unexpected_missing:
                    print(f"  ⚠️  {len(unexpected_missing)} unexpected missing keys (not text_decoder/lm_head):")
                    for key in list(unexpected_missing)[:5]:
                        print(f"      - {key}")
                    if len(unexpected_missing) > 5:
                        print(f"      ... and {len(unexpected_missing) - 5} more")
            
            if unexpected_keys:
                print(f"  ⚠️  {len(unexpected_keys)} unexpected keys in checkpoint (will be ignored)")
                for key in list(unexpected_keys)[:5]:
                    print(f"      - {key}")
                if len(unexpected_keys) > 5:
                    print(f"      ... and {len(unexpected_keys) - 5} more")
            
            # Check if speech_encoder keys were loaded successfully
            speech_encoder_keys_loaded = [k for k in state_dict.keys() if k.startswith("speech_encoder.")]
            if speech_encoder_keys_loaded:
                print(f"  ✓ Successfully loaded {len(speech_encoder_keys_loaded)} speech_encoder keys from checkpoint")
            
            # Get model state dict AFTER loading checkpoint (for comparison)
            print("  Step 2.3: Capturing model state AFTER loading checkpoint...")
            model_state_dict_after = {k: v.clone() if isinstance(v, torch.Tensor) else v 
                                     for k, v in model.state_dict().items()}
            
            # Show checkpoint metadata if available
            if isinstance(checkpoint, dict) and "step" in checkpoint:
                print(f"  Checkpoint info: step={checkpoint.get('step', '?')}, "
                    f"epoch={checkpoint.get('epoch', '?')}, stage={checkpoint.get('stage', '?')}")
            
            # Print state dict summary (use full checkpoint state dict for analysis)
            print("\n  Step 3: Analyzing checkpoint state dict...")
            print_state_dict_summary(state_dict_full, model_state_dict_before)
            
            # Compare model parameters before and after loading checkpoint
            print("\n  Step 4: Comparing model parameters before and after loading checkpoint...")
            compare_model_params_before_after(
                model_state_dict_before, 
                model_state_dict_after, 
                checkpoint_state_dict=state_dict  # Only speech_encoder keys that were actually loaded
            )
        
    else:
        print(f"Loading model from HuggingFace")
        # Load pretrained model using model_utils
        model, model_config, _ = load_pretrained_model(config)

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
        vie_col="Tiếng Việt",
        eng_col="Tiếng Anh",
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

