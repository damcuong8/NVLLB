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
DEFAULT_CONFIG_PATH = Path(__file__).with_name("eval_config.yaml")


def _setup_logging(log_level: str = "INFO") -> None:
    level = getattr(logging, (log_level or "INFO").upper(), logging.INFO)
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def _create_evaluator(model, config):
    model = model.cuda()
    model.eval()
    torch.compile(model)
    logger.info("Model loaded successfully")

    processor_path = getattr(config, "model_name_or_path", "facebook/seamless-m4t-v2-large")
    processor = AutoProcessor.from_pretrained(processor_path, local_files_only=True)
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
    target_lang = getattr(args, "target_lang", "vie")
    stage = "test_eng" if target_lang == "eng" else "test"
    logger.info("Running evaluation on: %s", args.test_csv)
    logger.info("Target language: %s (audio column: %s)", target_lang, args.audio_col)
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
        stage=stage,
        global_step=0,
        target_lang=target_lang,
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

def _parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default=str(DEFAULT_CONFIG_PATH))
    parser.add_argument("--checkpoint", type=str, nargs="*")
    parser.add_argument("--test_csv", type=str, nargs="*")
    parser.add_argument("--audio_col", type=str)
    parser.add_argument("--beam_size", type=int)
    parser.add_argument("--batch_size", type=int)
    parser.add_argument("--max_samples", type=int)
    parser.add_argument("--log_level", type=str)
    parser.add_argument("--target_lang", type=str, default="vie")
    
    args, _ = parser.parse_known_args()
    
    if os.path.exists(args.config):
        with open(args.config, "r", encoding="utf-8") as f:
            yaml_config = yaml.safe_load(f)
        if yaml_config:
            for k, v in yaml_config.items():
                if getattr(args, k, None) is None:
                    setattr(args, k, v)
                    
    if getattr(args, "log_level", None) is None:
        args.log_level = "INFO"
    if getattr(args, "beam_size", None) is None:
        args.beam_size = 5
    if getattr(args, "batch_size", None) is None:
        args.batch_size = 1
        
    return args

def _normalize_test_csv_input(test_csv):
    if not test_csv:
        return []
    if isinstance(test_csv, str):
        return [test_csv]
    return list(test_csv)

def _validate_test_csv(test_csv_list):
    for f in test_csv_list:
        if not os.path.exists(f):
            logger.warning("Test CSV not found: %s", f)

def _normalize_list_input(lst):
    if not lst:
        return []
    if isinstance(lst, str):
        return [lst]
    return list(lst)

def _build_config():
    return TrainingConfig()

def _load_weights_into_model(model, checkpoint_path):
    try:
        from checkpoint_utils import load_checkpoint
        metadata = load_checkpoint(checkpoint_path, model)
        return True
    except Exception as e:
        logger.error("Error loading checkpoint %s: %s", checkpoint_path, e)
        return False

def main():
    args = _parse_args()
    _setup_logging(args.log_level)
    
    # Normalize inputs
    args.test_csv = _normalize_test_csv_input(args.test_csv)
    _validate_test_csv(args.test_csv)
    
    checkpoints = _normalize_list_input(args.checkpoint)
    if not checkpoints:
        logger.warning("No checkpoints provided. Evaluating base pretrained model.")
        checkpoints = [None]

    config = _build_config()
    config.lowercase = getattr(args, "lowercase", False)
    
    # Load base model once
    logger.info("Initializing base model...")
    config.use_kd = False
    model, _, _ = load_pretrained_model(config)
    
    # Setup evaluator once
    evaluator = _create_evaluator(model, config)
    
    for i, checkpoint_path in enumerate(checkpoints):
        logger.info("\n" + "#"*80)
        logger.info(f"PROCESSING CHECKPOINT {i+1}/{len(checkpoints)}: {checkpoint_path or 'Base Model'}")
        logger.info("#"*80)
        
        if checkpoint_path:
            success = _load_weights_into_model(model, checkpoint_path)
            if not success:
                logger.error(f"Skipping checkpoint: {checkpoint_path}")
                continue
        
        # Update args.checkpoint for downstream functions (_save_results uses it)
        args.checkpoint = checkpoint_path
        
        # Run evaluation
        bleu_scores = _run_evaluation(evaluator, args)
        
        # Log and save results
        _log_metrics(bleu_scores, args.max_samples)
        _save_results(bleu_scores, args)
        
        logger.info(f"Finished evaluation for: {checkpoint_path or 'Base Model'}")

if __name__ == "__main__":
    main()