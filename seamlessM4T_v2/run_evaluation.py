#!/usr/bin/env python3
"""
Standalone script to test evaluation on a trained model checkpoint.

Usage:
    python test_evaluation.py path/to/checkpoint.pt --test_csv Test_S2T_Bahnar/oneway_test.csv
"""

import argparse
import csv
import json
import logging
import os
import sys
import datetime
from pathlib import Path
from collections import defaultdict
from typing import List, Union

import torch
import yaml
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor

from configs import TrainingConfig
from model_utils import load_pretrained_model
from evaluation import Evaluator
from seamlessm4t_v2 import SeamlessM4Tv2ForSpeechToText
from checkpoint_utils import load_checkpoint

logger = logging.getLogger(__name__)
DEFAULT_CONFIG_PATH = Path(__file__).with_name("run_evaluation.config.yaml")


def _setup_logging(log_level: str = "INFO") -> None:
    level = getattr(logging, (log_level or "INFO").upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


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

def _load_yaml_config(config_path: str | None) -> dict:
    if not config_path:
        return {}
    config_file = Path(config_path)
    if not config_file.is_file():
        raise FileNotFoundError(f"Config file not found: {config_file}")
    with open(config_file, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise ValueError(f"YAML config must be a mapping/object: {config_file}")
    return data


def _parse_args():
    pre_parser = argparse.ArgumentParser(add_help=False)
    pre_parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH), help="Path to YAML config file")
    pre_args, _ = pre_parser.parse_known_args()
    yaml_defaults = _load_yaml_config(pre_args.config)

    parser = argparse.ArgumentParser(description="Test evaluation on Speech-to-Text model")
    parser.add_argument("--config", type=str, default=pre_args.config, help="Path to YAML config file")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=yaml_defaults.get("checkpoint"),
        help="Path to local PyTorch checkpoint (.bin/.pt/.safetensors)",
    )

    parser.add_argument(
        "--test_csv",
        type=str,
        default=yaml_defaults.get("test_csv"),
        help="Path to test CSV (default: first existing among Bahnar_data/final_dataset/..., final_dataset/..., Test_S2T_Bahnar/oneway_test.csv)",
    )
    parser.add_argument("--audio_col", type=str, default=yaml_defaults.get("audio_col", "Audio_path"), help="Column name for audio files")
    parser.add_argument("--beam_size", type=int, default=yaml_defaults.get("beam_size", 5), help="Beam size for beam search")
    parser.add_argument("--max_samples", type=int, default=yaml_defaults.get("max_samples"), help="Maximum samples to evaluate (None for all)")
    parser.add_argument("--batch_size", type=int, default=yaml_defaults.get("batch_size", 8), help="Batch size (typically 1 for beam search)")
    parser.add_argument("--log_level", type=str, default=yaml_defaults.get("log_level", "INFO"), help="Logging level: DEBUG, INFO, WARNING, ERROR")
    return parser.parse_args()


def _normalize_test_csv_input(test_csv: Union[str, List[str], None]) -> Union[str, List[str], None]:
    if test_csv is None:
        return None
    if isinstance(test_csv, list):
        return [str(p).strip() for p in test_csv if str(p).strip()]
    if isinstance(test_csv, str):
        value = test_csv.strip()
        if not value:
            return None
        # Allow comma-separated values from CLI.
        if "," in value:
            parts = [p.strip() for p in value.split(",") if p.strip()]
            return parts
        return value
    raise ValueError("test_csv must be a string or list of strings")


def _validate_test_csv(test_csv: Union[str, List[str], None]) -> None:
    if test_csv is None:
        logger.error("Error: test CSV not provided")
        sys.exit(1)

    paths = test_csv if isinstance(test_csv, list) else [test_csv]
    missing_paths = [path for path in paths if not os.path.isfile(path)]
    if missing_paths:
        logger.error("Error: test CSV file(s) not found: %s", ", ".join(missing_paths))
        sys.exit(1)


def _build_config():
    return TrainingConfig(
        use_kd=False,
        use_token_kd=False,
        use_encoder_kd=False,
    )


def _load_model_and_checkpoint(config, checkpoint_path: str):
    logger.info("Loading model from checkpoint: %s", checkpoint_path)
    model, _, _ = load_pretrained_model(config)

    model_state_dict_before = {k: v.clone().cpu() for k, v in model.state_dict().items()}

    checkpoint_metadata = None
    try:
        checkpoint_metadata = load_checkpoint(
            checkpoint_path=checkpoint_path,
            model=model,
            strict=True,
        )
    except FileNotFoundError:
        logger.warning("Checkpoint not found at %s; continuing with pretrained weights.", checkpoint_path)
    except Exception as exc:
        logger.error("Failed to load checkpoint via new loader: %s", exc)
        raise

    if checkpoint_metadata is not None:
        logger.info(
            "Checkpoint metadata: epoch=%s, step=%s, stage=%s",
            checkpoint_metadata.get("epoch", "?"),
            checkpoint_metadata.get("step", "?"),
            checkpoint_metadata.get("stage", "?"),
        )

    model_state_dict_after = {k: v.clone().cpu() for k, v in model.state_dict().items()}
    checkpoint_state_dict = model_state_dict_after

    print_state_dict_summary(checkpoint_state_dict, model_state_dict=model_state_dict_before)
    compare_model_params_before_after(
        model_state_dict_before=model_state_dict_before,
        model_state_dict_after=model_state_dict_after,
        checkpoint_state_dict=checkpoint_state_dict,
    )
    return model


def _create_evaluator(model, config):
    model = model.cuda()
    model.eval()
    torch.compile(model)
    logger.info("Model loaded successfully")

    processor = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large")
    feature_extractor = SeamlessM4TFeatureExtractor(
        feature_size=80,
        sampling_rate=16000,
        num_mel_bins=80,
        padding_value=0.0,
        stride=2,
    )

    return Evaluator(
        model=model,
        processor=processor,
        feature_extractor=feature_extractor,
        config=config,
        rank=0,
    )


def _run_evaluation(evaluator, args):
    logger.info("Running evaluation on: %s", args.test_csv)
    logger.info("Beam size: %s", args.beam_size)
    if args.max_samples:
        logger.info("Max samples: %s", args.max_samples)

    return evaluator.evaluate(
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


def _flatten_metrics(metrics: dict) -> dict:
    """Flatten grouped metrics for CLI logging/saving."""
    flat_metrics = {}
    for metric_name, metric_value in metrics.items():
        if isinstance(metric_value, dict):
            for sub_metric_name, sub_metric_value in metric_value.items():
                flat_metrics[f"{metric_name}/{sub_metric_name}"] = float(sub_metric_value)
        else:
            flat_metrics[metric_name] = float(metric_value)
    return flat_metrics


def _log_metrics(bleu_scores: dict, max_samples):
    bleu_scores = _flatten_metrics(bleu_scores)
    logger.info("%s", "\n" + "=" * 70)
    logger.info("EVALUATION RESULTS (Average across all samples)")
    logger.info("%s", "=" * 70)
    if max_samples:
        logger.info("Evaluated %s samples", max_samples)
    for metric, score in bleu_scores.items():
        logger.info("%s: %.2f%%", metric.upper(), score * 100)
    logger.info("%s", "=" * 70)


def _save_results(bleu_scores: dict, args):
    bleu_scores = _flatten_metrics(bleu_scores)
    output_dir = Path("output/evaluation_results")
    output_dir.mkdir(parents=True, exist_ok=True)

    checkpoint_name = "pretrained"
    if args.checkpoint:
        checkpoint_name = os.path.basename(args.checkpoint.rstrip("/"))
        if not checkpoint_name:
            checkpoint_name = os.path.basename(os.path.dirname(args.checkpoint.rstrip("/")))

    if isinstance(args.test_csv, list):
        if args.test_csv and all(isinstance(item, list) for item in args.test_csv):
            test_dataset_name = f"grouped_{len(args.test_csv)}groups"
        else:
            test_dataset_name = f"combined_{len(args.test_csv)}files"
    else:
        test_dataset_name = os.path.splitext(os.path.basename(args.test_csv))[0]
    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")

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
        "metrics_percent": {metric: float(score * 100) for metric, score in bleu_scores.items()},
    }

    json_filename = output_dir / f"results_{checkpoint_name}_{test_dataset_name}_{timestamp}.json"
    with open(json_filename, "w", encoding="utf-8") as f:
        json.dump(results_json, f, indent=2, ensure_ascii=False)
    logger.info("Results saved to: %s", json_filename)

    csv_filename = output_dir / "evaluation_summary.csv"
    csv_exists = csv_filename.exists()

    with open(csv_filename, "a", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        if not csv_exists:
            header = ["timestamp", "checkpoint", "test_dataset", "beam_size", "batch_size", "max_samples"]
            header.extend([f"{metric}_score" for metric in bleu_scores.keys()])
            writer.writerow(header)

        row = [
            timestamp,
            checkpoint_name,
            test_dataset_name,
            args.beam_size,
            args.batch_size,
            args.max_samples if args.max_samples else "all",
        ]
        row.extend([float(score) for score in bleu_scores.values()])
        writer.writerow(row)

    logger.info("Summary appended to: %s", csv_filename)


def main():
    args = _parse_args()
    _setup_logging(args.log_level)
    args.test_csv = _normalize_test_csv_input(args.test_csv)
    _validate_test_csv(args.test_csv)
    config = _build_config()
    model = _load_model_and_checkpoint(config, args.checkpoint)
    evaluator = _create_evaluator(model, config)
    bleu_scores = _run_evaluation(evaluator, args)
    _log_metrics(bleu_scores, args.max_samples)
    _save_results(bleu_scores, args)

if __name__ == "__main__":
    main()

