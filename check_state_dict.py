#!/usr/bin/env python3
"""
Script to check checkpoint state dict and compare with model's expected state dict.

Usage:
    python check_state_dict.py --checkpoint output/checkpoints/checkpoint-1834
"""

import argparse
import os
import torch
from collections import defaultdict

from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText
from seamless_m4t_v2_config import SeamlessM4Tv2Config


def load_checkpoint_state_dict(checkpoint_path: str):
    """Load state dict from checkpoint, handling different formats."""
    if os.path.isdir(checkpoint_path):
        # Try pytorch_model.bin first
        pytorch_model_path = os.path.join(checkpoint_path, "pytorch_model.bin")
        if os.path.exists(pytorch_model_path):
            checkpoint_path = pytorch_model_path
        else:
            # Try model.safetensors.index.json
            index_path = os.path.join(checkpoint_path, "model.safetensors.index.json")
            if os.path.exists(index_path):
                print(f"⚠️  Found safetensors index, but this script only handles pytorch_model.bin")
                print(f"   Please convert to pytorch_model.bin or use safetensors library")
                return None, None
    
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
    
    print(f"Loading checkpoint from: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    
    # Check checkpoint structure
    print(f"\n📦 Checkpoint structure:")
    print(f"   Top-level keys: {list(checkpoint.keys())}")
    
    # Extract model state dict
    if "model" in checkpoint:
        state_dict = checkpoint["model"]
        print(f"   ✓ Found 'model' key with {len(state_dict)} parameters")
    else:
        # Assume the checkpoint itself is the state dict (HuggingFace format)
        state_dict = checkpoint
        print(f"   ✓ Checkpoint is state dict format with {len(state_dict)} parameters")
    
    # Get metadata if available
    metadata = {
        "epoch": checkpoint.get("epoch", None),
        "step": checkpoint.get("step", None),
        "stage": checkpoint.get("stage", None),
    }
    
    return state_dict, metadata


def get_model_state_dict(model):
    """Get the model's expected state dict keys."""
    return model.state_dict()


def analyze_state_dicts(checkpoint_state_dict, model_state_dict):
    """Compare checkpoint and model state dicts."""
    checkpoint_keys = set(checkpoint_state_dict.keys())
    model_keys = set(model_state_dict.keys())
    
    # Keys in checkpoint but not in model (unexpected)
    unexpected_keys = checkpoint_keys - model_keys
    
    # Keys in model but not in checkpoint (missing)
    missing_keys = model_keys - checkpoint_keys
    
    # Keys in both (matched)
    matched_keys = checkpoint_keys & model_keys
    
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
    
    print(f"\n{'='*80}")
    print(f"📊 STATE DICT ANALYSIS")
    print(f"{'='*80}")
    print(f"\nTotal keys in checkpoint: {len(checkpoint_keys)}")
    print(f"Total keys in model:      {len(model_keys)}")
    print(f"Matched keys:             {len(matched_keys)}")
    print(f"Missing keys:             {len(missing_keys)}")
    print(f"Unexpected keys:           {len(unexpected_keys)}")
    
    # Show missing keys grouped by component
    if missing_keys:
        print(f"\n❌ MISSING KEYS (in model but not in checkpoint):")
        missing_groups = group_keys(missing_keys)
        for component, keys in sorted(missing_groups.items()):
            print(f"\n   [{component}] ({len(keys)} keys):")
            for key in keys[:10]:  # Show first 10
                shape = model_state_dict[key].shape if key in model_state_dict else "?"
                print(f"      - {key} {shape}")
            if len(keys) > 10:
                print(f"      ... and {len(keys) - 10} more")
    
    # Show unexpected keys grouped by component
    if unexpected_keys:
        print(f"\n⚠️  UNEXPECTED KEYS (in checkpoint but not in model):")
        unexpected_groups = group_keys(unexpected_keys)
        for component, keys in sorted(unexpected_groups.items()):
            print(f"\n   [{component}] ({len(keys)} keys):")
            for key in keys[:10]:  # Show first 10
                shape = checkpoint_state_dict[key].shape if key in checkpoint_state_dict else "?"
                print(f"      - {key} {shape}")
            if len(keys) > 10:
                print(f"      ... and {len(keys) - 10} more")
    
    # Show matched keys summary by component
    if matched_keys:
        print(f"\n✓ MATCHED KEYS (in both checkpoint and model):")
        matched_groups = group_keys(matched_keys)
        for component, keys in sorted(matched_groups.items()):
            print(f"   [{component}]: {len(keys)} keys")
    
    # Check for key name differences (e.g., linear_k vs k_proj)
    print(f"\n🔍 CHECKING KEY NAME PATTERNS:")
    checkpoint_patterns = defaultdict(set)
    model_patterns = defaultdict(set)
    
    for key in checkpoint_keys:
        # Extract pattern (e.g., "linear_k" from "speech_encoder.adapter.layers.0.self_attn.linear_k.weight")
        parts = key.split(".")
        if len(parts) >= 2:
            pattern = parts[-2] + "." + parts[-1]  # e.g., "linear_k.weight"
            checkpoint_patterns[pattern].add(key)
    
    for key in model_keys:
        parts = key.split(".")
        if len(parts) >= 2:
            pattern = parts[-2] + "." + parts[-1]
            model_patterns[pattern].add(key)
    
    # Find patterns that exist in checkpoint but not in model
    checkpoint_only_patterns = set(checkpoint_patterns.keys()) - set(model_patterns.keys())
    model_only_patterns = set(model_patterns.keys()) - set(checkpoint_patterns.keys())
    
    if checkpoint_only_patterns:
        print(f"   Patterns in checkpoint but NOT in model ({len(checkpoint_only_patterns)}):")
        for pattern in sorted(list(checkpoint_only_patterns))[:10]:
            example_key = list(checkpoint_patterns[pattern])[0]
            print(f"      - {pattern} (example: {example_key})")
        if len(checkpoint_only_patterns) > 10:
            print(f"      ... and {len(checkpoint_only_patterns) - 10} more")
    
    if model_only_patterns:
        print(f"   Patterns in model but NOT in checkpoint ({len(model_only_patterns)}):")
        for pattern in sorted(list(model_only_patterns))[:10]:
            example_key = list(model_patterns[pattern])[0]
            print(f"      - {pattern} (example: {example_key})")
        if len(model_only_patterns) > 10:
            print(f"      ... and {len(model_only_patterns) - 10} more")
    
    # Check specific problematic patterns mentioned in warnings
    warning_patterns = ["linear_k", "linear_q", "linear_v", "linear_out", "k_proj", "q_proj", "v_proj", "out_proj"]
    print(f"\n   Comparing attention weight naming:")
    for pattern in warning_patterns:
        ckpt_count = sum(1 for k in checkpoint_keys if pattern in k)
        model_count = sum(1 for k in model_keys if pattern in k)
        if ckpt_count != model_count:
            print(f"      {pattern}: checkpoint={ckpt_count}, model={model_count} ⚠️")
        else:
            print(f"      {pattern}: checkpoint={ckpt_count}, model={model_count}")
    
    # Check shape mismatches for matched keys
    print(f"\n🔍 SHAPE MISMATCHES (same key, different shape):")
    shape_mismatches = []
    for key in matched_keys:
        checkpoint_shape = checkpoint_state_dict[key].shape
        model_shape = model_state_dict[key].shape
        if checkpoint_shape != model_shape:
            shape_mismatches.append((key, checkpoint_shape, model_shape))
    
    if shape_mismatches:
        for key, ckpt_shape, model_shape in shape_mismatches[:10]:
            print(f"   - {key}: checkpoint {ckpt_shape} != model {model_shape}")
        if len(shape_mismatches) > 10:
            print(f"   ... and {len(shape_mismatches) - 10} more")
    else:
        print(f"   ✓ No shape mismatches found")
    
    return {
        "missing": missing_keys,
        "unexpected": unexpected_keys,
        "matched": matched_keys,
        "shape_mismatches": shape_mismatches,
    }


def check_tied_weights(model):
    """Check which weights are tied in the model."""
    print(f"\n🔗 TIED WEIGHTS:")
    tied_keys = getattr(model, "_tied_weights_keys", [])
    if tied_keys:
        print(f"   Model defines tied weights: {tied_keys}")
        
        # Check if weights are actually tied
        if hasattr(model, "lm_head") and hasattr(model, "text_decoder"):
            if hasattr(model.text_decoder, "embed_tokens"):
                embed_weight = model.text_decoder.embed_tokens.weight
                lm_head_weight = model.lm_head.weight
                if embed_weight is lm_head_weight:
                    print(f"   ✓ lm_head.weight and text_decoder.embed_tokens.weight are tied (same object)")
                elif torch.equal(embed_weight, lm_head_weight):
                    print(f"   ✓ lm_head.weight and text_decoder.embed_tokens.weight have same values")
                else:
                    print(f"   ⚠️  lm_head.weight and text_decoder.embed_tokens.weight are NOT tied")
    else:
        print(f"   No tied weights defined")


def check_from_pretrained_compatibility(checkpoint_path: str):
    """Check if checkpoint is compatible with from_pretrained format."""
    print(f"\n🔍 CHECKING from_pretrained COMPATIBILITY:")
    
    if os.path.isdir(checkpoint_path):
        # Check for HuggingFace format files
        pytorch_model_bin = os.path.join(checkpoint_path, "pytorch_model.bin")
        config_json = os.path.join(checkpoint_path, "config.json")
        model_safetensors = os.path.join(checkpoint_path, "model.safetensors")
        model_safetensors_index = os.path.join(checkpoint_path, "model.safetensors.index.json")
        
        print(f"   Directory structure:")
        print(f"      pytorch_model.bin:           {'✓' if os.path.exists(pytorch_model_bin) else '✗'}")
        print(f"      config.json:                 {'✓' if os.path.exists(config_json) else '✗'}")
        print(f"      model.safetensors:           {'✓' if os.path.exists(model_safetensors) else '✗'}")
        print(f"      model.safetensors.index.json: {'✓' if os.path.exists(model_safetensors_index) else '✗'}")
        
        # Check if pytorch_model.bin is in HuggingFace format (direct state dict) or wrapped format
        if os.path.exists(pytorch_model_bin):
            checkpoint = torch.load(pytorch_model_bin, map_location="cpu")
            if "model" in checkpoint:
                print(f"\n   ⚠️  WARNING: pytorch_model.bin contains 'model' key wrapper")
                print(f"      This is NOT compatible with from_pretrained()")
                print(f"      from_pretrained() expects direct state dict, not wrapped in 'model' key")
                print(f"      Solution: Extract checkpoint['model'] and save as new pytorch_model.bin")
                return False
            else:
                print(f"\n   ✓ pytorch_model.bin is in HuggingFace format (direct state dict)")
                return True
    else:
        print(f"   Checkpoint is a file, not a directory")
        print(f"   from_pretrained() expects a directory with config.json and model files")
        return False


def main():
    parser = argparse.ArgumentParser(description="Check checkpoint state dict")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="output/checkpoints/checkpoint-1834",
        help="Path to checkpoint directory or file",
    )
    parser.add_argument(
        "--base_model",
        type=str,
        default=None,
        help="Path to base model for comparison (optional)",
    )
    args = parser.parse_args()
    
    # Load checkpoint state dict
    checkpoint_state_dict, metadata = load_checkpoint_state_dict(args.checkpoint)
    if checkpoint_state_dict is None:
        return
    
    if metadata:
        print(f"\n📋 Checkpoint metadata:")
        for key, value in metadata.items():
            if value is not None:
                print(f"   {key}: {value}")
    
    # Check from_pretrained compatibility
    check_from_pretrained_compatibility(args.checkpoint)
    
    # Create model to get expected state dict
    print(f"\n🏗️  Creating model instance to get expected state dict...")
    config = SeamlessM4Tv2Config()
    
    # Try to load from checkpoint first (to see what from_pretrained does)
    try:
        print(f"   Attempting from_pretrained({args.checkpoint})...")
        model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
            args.checkpoint,
            local_files_only=True,
            low_cpu_mem_usage=False,
        )
        print(f"   ✓ Model loaded successfully")
    except Exception as e:
        print(f"   ✗ Failed to load with from_pretrained: {e}")
        print(f"   Creating fresh model instead...")
        # Create fresh model
        if args.base_model:
            model = SeamlessM4Tv2ForSpeechToText.from_pretrained(
                args.base_model,
                local_files_only=True,
                low_cpu_mem_usage=False,
            )
        else:
            model = SeamlessM4Tv2ForSpeechToText(config)
    
    # Get model's expected state dict
    model_state_dict = get_model_state_dict(model)
    
    # Check tied weights
    check_tied_weights(model)
    
    # Analyze state dicts
    analysis = analyze_state_dicts(checkpoint_state_dict, model_state_dict)
    
    # Summary
    print(f"\n{'='*80}")
    print(f"📝 SUMMARY")
    print(f"{'='*80}")
    print(f"Missing keys: {len(analysis['missing'])}")
    if analysis['missing']:
        print(f"   These keys will be initialized with default values")
        print(f"   This is normal if they are tied weights or newly added components")
    print(f"Unexpected keys: {len(analysis['unexpected'])}")
    if analysis['unexpected']:
        print(f"   These keys will be ignored when loading")
    print(f"Shape mismatches: {len(analysis['shape_mismatches'])}")
    if analysis['shape_mismatches']:
        print(f"   ⚠️  WARNING: Shape mismatches will cause errors when loading!")
    
    # Check if missing keys are tied weights
    if analysis['missing']:
        tied_keys = getattr(model, "_tied_weights_keys", [])
        missing_tied = [k for k in analysis['missing'] if k in tied_keys]
        if missing_tied:
            print(f"\n   Note: {len(missing_tied)} missing keys are tied weights:")
            for key in missing_tied[:5]:
                print(f"      - {key}")
            print(f"   These are expected to be missing if the tied weight exists")


if __name__ == "__main__":
    main()

