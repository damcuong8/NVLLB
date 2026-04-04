#!/usr/bin/env python3
"""
Standalone script to test evaluation on a trained model checkpoint.

Usage:
    python test_evaluation.py path/to/checkpoint.pt --test_csv Test_S2T_Bahnar/oneway_test.csv
"""

import argparse
import csv
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

# Thư mục gốc repo S2T (nơi đặt test_evaluation.py) — dùng resolve path CSV/checkpoint tương đối
REPO_ROOT = Path(__file__).resolve().parent
# File test thực tế nằm dưới Bahnar_data (không phải S2T/final_dataset/...)
_TEST_CSV_CANDIDATES = [
    REPO_ROOT / "Bahnar_data" / "final_dataset" / "test_csv" / "test_500.csv",
    REPO_ROOT / "final_dataset" / "test_csv" / "test_500.csv",
    REPO_ROOT / "Test_S2T_Bahnar" / "oneway_test.csv",
]


def _default_test_csv() -> str:
    for p in _TEST_CSV_CANDIDATES:
        if p.is_file():
            return str(p.resolve())
    return str(_TEST_CSV_CANDIDATES[0].resolve())


def _resolve_data_path(path: str) -> str:
    """Nếu path tương đối: thử CWD trước, rồi REPO_ROOT (để chạy từ bất kỳ đâu)."""
    path = (path or "").strip()
    if not path:
        return path
    if os.path.isabs(path):
        return path
    if os.path.isfile(path):
        return os.path.abspath(path)
    for base in (REPO_ROOT, REPO_ROOT / "Bahnar_data"):
        alt = base / path
        if alt.is_file():
            return str(alt.resolve())
    return path

import torch
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from configs import TrainingConfig
from model_utils import load_pretrained_model
from evaluation import Evaluator
from speech2text_model_v2 import SeamlessM4Tv2ForSpeechToText
from checkpoint_utils import load_checkpoint
from safetensors.torch import safe_open
from torch.distributed.checkpoint.format_utils import dcp_to_torch_save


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


def _load_checkpoint_state_dict(checkpoint_path: str):
    """Load state dict from checkpoint file for comparison purposes."""
    if not os.path.exists(checkpoint_path):
        print(f"  ⚠️  Checkpoint file not found: {checkpoint_path}")
        return None, None
    
    try:
        # Try loading as PyTorch checkpoint first
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        # Debug: print checkpoint structure
        if isinstance(checkpoint, dict):
            print(f"  [DEBUG] Checkpoint file: {checkpoint_path}")
            print(f"  [DEBUG] Checkpoint top-level keys: {list(checkpoint.keys())}")
            
            # Check for model key
            if "model" in checkpoint:
                state_dict = checkpoint["model"]
                print(f"  [DEBUG] Found 'model' key with {len(state_dict)} parameters")
                if isinstance(state_dict, dict) and len(state_dict) == 0:
                    print(f"  ⚠️  WARNING: 'model' key exists but is empty!")
            else:
                # Check if checkpoint is directly a state dict (HuggingFace format)
                # Filter out non-tensor keys (like epoch, step, etc.)
                tensor_keys = {k: v for k, v in checkpoint.items() if isinstance(v, torch.Tensor)}
                non_tensor_keys = {k: v for k, v in checkpoint.items() if not isinstance(v, torch.Tensor)}
                
                if tensor_keys:
                    state_dict = tensor_keys
                    print(f"  [DEBUG] Checkpoint is state dict format with {len(state_dict)} parameters")
                    if non_tensor_keys:
                        print(f"  [DEBUG] Non-tensor keys in checkpoint: {list(non_tensor_keys.keys())}")
                else:
                    print(f"  ⚠️  WARNING: Checkpoint has no tensor keys! Non-tensor keys: {list(non_tensor_keys.keys())}")
                    return None, checkpoint
        else:
            print(f"  ⚠️  Checkpoint is not a dictionary: {type(checkpoint)}")
            return None, None
        
        return state_dict, checkpoint
    except Exception as e:
        print(f"  ⚠️  Failed to load checkpoint state dict for comparison: {e}")
        import traceback
        print(f"  [DEBUG] Traceback: {traceback.format_exc()}")
        return None, None


def main():
    parser = argparse.ArgumentParser(description="Test evaluation on Speech-to-Text model")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default="output/checkpoints/checkpoint-1847",
        help="Path to local PyTorch checkpoint (.bin/.pt/.safetensors)",
    )

    parser.add_argument(
        "--test_csv",
        type=str,
        default=_default_test_csv(),
        help="Path to test CSV (default: first existing among Bahnar_data/final_dataset/..., final_dataset/..., Test_S2T_Bahnar/oneway_test.csv)",
    )
    parser.add_argument("--audio_col", type=str, default="Audio_path", help="Column name for audio files")
    parser.add_argument("--beam_size", type=int, default=5, help="Beam size for beam search")
    parser.add_argument("--max_samples", type=int, default=500, help="Maximum samples to evaluate (None for all)")
    parser.add_argument("--batch_size", type=int, default=8, help="Batch size (typically 1 for beam search)")
    args = parser.parse_args()

    args.test_csv = _resolve_data_path(args.test_csv)
    if not os.path.isfile(args.test_csv):
        tried = "\n".join(f"    - {p}" for p in _TEST_CSV_CANDIDATES)
        print(
            "Error: test CSV not found.\n"
            f"  Resolved path: {args.test_csv}\n"
            f"  S2T repo root:  {REPO_ROOT}\n"
            "  Default search order:\n"
            f"{tried}\n"
            "  Pass --test_csv=/absolute/path/to/your.csv",
            file=sys.stderr,
        )
        sys.exit(1)

    # Load config
    config = TrainingConfig(
        use_kd=False,
        use_token_kd=False,
        use_encoder_kd=False
    )
    

    if args.checkpoint is not None:
        checkpoint_path = args.checkpoint
        
        print(f"Loading model from checkpoint: {checkpoint_path}")
        
        def _ensure_torch_checkpoint(path: str) -> str:
            """Convert DCP shards to pytorch_model.bin if needed."""
            if os.path.isfile(path):
                return path
            if os.path.isdir(path):
                candidate = os.path.join(path, "pytorch_model.bin")
                if os.path.isfile(candidate):
                    return candidate
                metadata_file = os.path.join(path, ".metadata")
                has_dcp = os.path.isfile(metadata_file) or any(
                    entry.startswith("__") and entry.endswith(".distcp")
                    for entry in os.listdir(path)
                    if os.path.isdir(os.path.join(path, entry))
                )
                if has_dcp:
                    print("  Detected DCP checkpoint; converting to pytorch_model.bin ...")
                    try:
                        dcp_to_torch_save(path, candidate)
                        print(f"  ✓ Materialized Torch checkpoint at {candidate}")
                        return candidate
                    except Exception as exc:
                        print(f"  ❌ Failed to convert DCP checkpoint: {exc}")
            return path
        
        # First, load base model from pretrained weights
        print("  Step 1: Loading base model from pretrained weights...")
        model, model_config, _ = load_pretrained_model(config)
        
        # Save model state dict before loading checkpoint
        model_state_dict_before = {k: v.clone().cpu() for k, v in model.state_dict().items()}
        
        # Then, load checkpoint state dict via the new helper
        checkpoint_path = _ensure_torch_checkpoint(checkpoint_path)
        
        print("  Step 2: Loading checkpoint using checkpoint_utils.load_checkpoint...")
        checkpoint_metadata = None
        try:
            checkpoint_metadata = load_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                strict=True,
            )
        except FileNotFoundError:
            print(f"  ❌ Checkpoint not found at {checkpoint_path}; continuing with pretrained weights.")
        except Exception as exc:
            print(f"  ❌ Failed to load checkpoint via new loader: {exc}")
            raise
        
        if checkpoint_metadata is not None:
            print(
                "  ✓ Checkpoint metadata: "
                f"epoch={checkpoint_metadata.get('epoch', '?')}, "
                f"step={checkpoint_metadata.get('step', '?')}, "
                f"stage={checkpoint_metadata.get('stage', '?')}"
            )
        
        # Save model state dict after loading checkpoint (this IS the checkpoint state dict)
        model_state_dict_after = {k: v.clone().cpu() for k, v in model.state_dict().items()}
        
        # Use model state dict after loading as the checkpoint state dict for comparison
        # This ensures we're comparing what was actually loaded into the model
        checkpoint_state_dict = model_state_dict_after
        
        # Print checkpoint state dict summary
        print_state_dict_summary(checkpoint_state_dict, model_state_dict=model_state_dict_before)
        
        # Compare model parameters before and after loading checkpoint
        compare_model_params_before_after(
            model_state_dict_before=model_state_dict_before,
            model_state_dict_after=model_state_dict_after,
            checkpoint_state_dict=checkpoint_state_dict,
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
    print("EVALUATION RESULTS (Average across all samples)")
    print("="*70)
    if args.max_samples:
        print(f"Evaluated {args.max_samples} samples")
    for metric, score in bleu_scores.items():
        print(f"{metric.upper()}: {score*100:.2f}%")
    print("="*70)
    
    # Save results to file
    try:
        import datetime
        from pathlib import Path
        
        # Create output directory
        output_dir = Path("output/evaluation_results")
        output_dir.mkdir(parents=True, exist_ok=True)
        
        # Extract checkpoint name for filename
        checkpoint_name = "pretrained"
        if args.checkpoint:
            checkpoint_name = os.path.basename(args.checkpoint.rstrip('/'))
            if not checkpoint_name:
                checkpoint_name = os.path.basename(os.path.dirname(args.checkpoint.rstrip('/')))
        
        # Extract test dataset name
        test_dataset_name = os.path.splitext(os.path.basename(args.test_csv))[0]
        
        # Create timestamp
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        
        # Save JSON results
        results_json = {
            "timestamp": timestamp,
            "checkpoint": args.checkpoint if args.checkpoint else "pretrained",
            "checkpoint_name": checkpoint_name,
            "test_csv": args.test_csv,
            "test_dataset_name": test_dataset_name,
            "beam_size": args.beam_size,
            "batch_size": args.batch_size,
            "max_samples": args.max_samples,
            "total_samples": args.max_samples if args.max_samples else "all",
            "metrics": {metric: float(score) for metric, score in bleu_scores.items()},
            "metrics_percent": {metric: float(score * 100) for metric, score in bleu_scores.items()}
        }
        
        json_filename = output_dir / f"results_{checkpoint_name}_{test_dataset_name}_{timestamp}.json"
        with open(json_filename, 'w', encoding='utf-8') as f:
            json.dump(results_json, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Results saved to: {json_filename}")
        
        # Save CSV summary (append mode for easy comparison)
        csv_filename = output_dir / "evaluation_summary.csv"
        csv_exists = csv_filename.exists()
        
        with open(csv_filename, 'a', encoding='utf-8', newline='') as f:
            writer = csv.writer(f)
            if not csv_exists:
                # Write header
                header = ["timestamp", "checkpoint", "test_dataset", "beam_size", "batch_size", "max_samples"]
                header.extend([f"{metric}_score" for metric in bleu_scores.keys()])
                writer.writerow(header)
            
            # Write row
            row = [
                timestamp,
                checkpoint_name,
                test_dataset_name,
                args.beam_size,
                args.batch_size,
                args.max_samples if args.max_samples else "all"
            ]
            row.extend([float(score) for score in bleu_scores.values()])
            writer.writerow(row)
        
        print(f"✓ Summary appended to: {csv_filename}")
        
    except Exception as e:
        print(f"⚠️  Warning: Failed to save results to file: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()

