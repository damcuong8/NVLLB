#!/usr/bin/env python3
"""Standalone evaluation script."""

import argparse
import json
import sys
import time
import torch
from pathlib import Path
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent))

from config.model_config import load_config
from data.dataset import S2TTDataset
from data.collator import S2TTCollator
from model.model_loader import load_model_and_tokenizer
from evaluation.beam_search import create_beam_search_generator
from utils.logging_utils import setup_logger
from utils.metrics import compute_all_metrics


def main():
    parser = argparse.ArgumentParser(description="Evaluate S2TT model")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to a single checkpoint (.pt)")
    parser.add_argument("--checkpoint_dir", type=str, default=None, help="Path to directory of checkpoints (evaluates all .pt files)")
    parser.add_argument("--split", type=str, default="valid", help="Split to evaluate (valid/test)")
    parser.add_argument("--output_dir", type=str, default="eval_results", help="Directory to save predictions and metrics (default: eval_results)")
    parser.add_argument("--compile", action="store_true", help="Use torch.compile for inference (overrides config)")
    args = parser.parse_args()
    
    if args.checkpoint is None and args.checkpoint_dir is None:
        parser.error("Provide either --checkpoint or --checkpoint_dir")
    if args.checkpoint is not None and args.checkpoint_dir is not None:
        parser.error("Provide only one of --checkpoint or --checkpoint_dir")
    
    # Resolve checkpoint path(s)
    if args.checkpoint_dir is not None:
        ckpt_dir = Path(args.checkpoint_dir)
        if not ckpt_dir.is_dir():
            parser.error(f"Not a directory: {args.checkpoint_dir}")
        checkpoint_paths = sorted(ckpt_dir.glob("*.pt"))
        if not checkpoint_paths:
            parser.error(f"No .pt files in {args.checkpoint_dir}")
    else:
        checkpoint_paths = [Path(args.checkpoint)]
        if not checkpoint_paths[0].exists():
            parser.error(f"Checkpoint not found: {args.checkpoint}")
    
    # Load config
    config = load_config(args.config)
    
    # Setup logger
    logger = setup_logger(name="eval")
    
    # Device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"Using device: {device}")
    
    # Manifest and dataset (shared across checkpoints)
    manifest_path = config.data.valid_manifest
    if not Path(manifest_path).exists():
        logger.error(f"Manifest not found: {manifest_path}")
        return
    
    for ckpt_path in checkpoint_paths:
        ckpt_path = ckpt_path.resolve()
        logger.info(f"Evaluating checkpoint: {ckpt_path}")
        
        # Load model and tokenizer (per checkpoint)
        model, tokenizer = load_model_and_tokenizer(
            model_name=config.model.name,
            device=device,
            checkpoint_path=str(ckpt_path),
            tokenizer_name=config.data.tokenizer_name,
        )
        model.eval()
        
        # Optional torch.compile for inference
        use_compile = args.compile or getattr(config.evaluation, 'compile', False)
        if use_compile:
            try:
                from fairseq2.nn.batch_layout import BatchLayout
                _orig_init = BatchLayout.__init__
                @torch.compiler.disable
                def _patched_init(self, *args, **kwargs):
                    return _orig_init(self, *args, **kwargs)
                BatchLayout.__init__ = _patched_init
            except ImportError:
                pass
            model = torch.compile(
                model,
                mode=getattr(config.evaluation, 'compile_mode', 'default'),
                dynamic=True,
            )
            logger.info("Model compiled with torch.compile for inference")
        
        pad_idx = tokenizer.vocab_info.pad_idx if hasattr(tokenizer, 'vocab_info') else 0
        
        dataset = S2TTDataset(
            csv_path=manifest_path,
            tokenizer=tokenizer,
            audio_col=config.data.columns.audio,
            target_text_col=config.data.columns.target_text,
            source_text_col=config.data.columns.source_text,
            sample_rate=config.data.sample_rate,
            normalize_audio=config.data.normalize_audio,
            min_audio_len=config.data.min_audio_len,
            max_audio_len=config.data.max_audio_len,
            max_audio_seconds=config.data.max_audio_seconds,
            audio_prefix=config.data.audio_prefix,
            use_cache=config.data.use_cache,
        )
        eval_batch_size = getattr(config.evaluation, 'eval_batch_size', None) or config.data.batch_size
        dataloader = DataLoader(
            dataset,
            batch_size=eval_batch_size,
            shuffle=False,
            num_workers=config.data.num_workers,
            collate_fn=S2TTCollator(pad_idx=pad_idx),
            pin_memory=True,
        )
        
        beam_search_generator = create_beam_search_generator(
            model=model,
            beam_size=config.evaluation.beam_size,
            max_generation_length=config.evaluation.max_generation_length,
            length_norm=config.evaluation.length_norm,
            compression_window=config.evaluation.compression_window,
            compression_threshold=config.evaluation.compression_threshold,
        )
        
        all_hypotheses = []
        all_references = []
        
        t0 = time.perf_counter()
        with torch.no_grad():
            pbar = tqdm(dataloader, desc="Eval", unit="batch", leave=True)
            for batch_idx, batch in enumerate(pbar):
                batch.to(device)
                decoder_context_inputs, decoder_context_seq_lens, audio_embeddings = model(
                    batch, return_decoder_inputs=True
                )
                try:
                    hyp_seqs, hyp_lens = beam_search_generator.generate_hypotheses(
                        decoder_context_inputs=decoder_context_inputs,
                        decoder_context_seq_lens=decoder_context_seq_lens,
                        audio_embeddings=audio_embeddings,
                        batch=batch,
                    )
                    text_decoder = tokenizer.create_decoder(skip_special_tokens=True)
                    for i in range(len(hyp_lens)):
                        all_hypotheses.append(text_decoder(hyp_seqs[i][:hyp_lens[i]]))
                    if hasattr(batch, 'example') and 'target_text' in batch.example:
                        all_references.extend(batch.example['target_text'])
                except Exception as e:
                    logger.error(f"Batch {batch_idx} failed: {e}")
                    import traceback
                    logger.error(traceback.format_exc())
                pbar.set_postfix(samples=len(all_hypotheses), refresh=True)
        elapsed = time.perf_counter() - t0
        
        if len(all_hypotheses) != len(all_references):
            logger.error(f"Mismatch: {len(all_hypotheses)} hyps vs {len(all_references)} refs")
            continue
        
        metrics = compute_all_metrics(all_hypotheses, all_references)
        
        samples_per_sec = len(all_hypotheses) / elapsed if elapsed > 0 else 0
        print("\n" + "=" * 60)
        print("EVALUATION RESULTS")
        print("=" * 60)
        print(f"Checkpoint: {ckpt_path}")
        print(f"Dataset: {manifest_path}")
        print(f"Samples: {len(all_hypotheses)}")
        print(f"Time: {elapsed:.1f}s total | {samples_per_sec:.2f} samples/s")
        print("-" * 60)
        for metric, value in metrics.items():
            print(f"{metric.upper():10s}: {value:7.2f}")
        print("=" * 60)
        
        # Always save predictions (HYP/REF) and metrics to output_dir
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        stem = ckpt_path.stem
        pred_path = out_dir / f"{stem}_predictions.txt"
        with open(pred_path, 'w', encoding='utf-8') as f:
            for hyp, ref in zip(all_hypotheses, all_references):
                f.write(f"HYP: {hyp}\nREF: {ref}\n\n")
        logger.info(f"Saved predictions to: {pred_path}")
        metrics_path = out_dir / f"{stem}_metrics.json"
        metrics_to_save = {
            "checkpoint": str(ckpt_path),
            "dataset": manifest_path,
            "num_samples": len(all_hypotheses),
            "elapsed_sec": round(elapsed, 2),
            "samples_per_sec": round(samples_per_sec, 4),
            **metrics,
        }
        with open(metrics_path, 'w', encoding='utf-8') as f:
            json.dump(metrics_to_save, f, ensure_ascii=False, indent=2)
        logger.info(f"Saved metrics to: {metrics_path}")
        
        # Free GPU memory before loading next checkpoint
        del model, beam_search_generator
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
