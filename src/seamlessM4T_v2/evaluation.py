"""
Evaluation module for Speech-to-Text model
Supports BLEU-1 to BLEU-4 with beam search decoding.
Fixed for FSDP/Distributed training to prevent deadlock.
"""

import os
import sys
import json
import logging
import copy
import traceback
from datetime import datetime
from typing import Dict, List, Optional, Union
from tqdm import tqdm
from contextlib import nullcontext

import torch
from torch.utils.data import DataLoader
import torch.distributed as dist
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.fsdp import FullyShardedDataParallel

from datasets import ViBaSpeechToTextDataset, DataCollatorSpeechToText
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor, GenerationConfig
import sacrebleu


class Evaluator:
    """
    Evaluator for Speech-to-Text model with BLEU metrics.
    Safe for Distributed Data Parallel (DDP) and Fully Sharded Data Parallel (FSDP).
    """
    
    def __init__(
        self,
        model,
        processor: AutoProcessor,
        feature_extractor: SeamlessM4TFeatureExtractor,
        config,
        rank: int = 0,
    ):
        self.model = model
        self.processor = processor
        self.feature_extractor = feature_extractor
        self.config = config
        self.rank = rank
        
        self._setup_generation_config()

    def _setup_generation_config(self):
        """Helper to setup and patch generation config."""
        local_model_path = getattr(self.config, "model_name_or_path")
        hf_fallback_repo = getattr(self.config, "hf_repo_id", "facebook/seamless-m4t-v2-large")
        try:
            self.generation_config = GenerationConfig.from_pretrained(local_model_path)
            if self.rank == 0:
                print(f"✓ Loaded generation config from {local_model_path}")
        except Exception as e:
            if self.rank == 0:
                print(f"Warning: Failed to load generation config from {local_model_path}: {e}")
            try:
                self.generation_config = GenerationConfig.from_pretrained(hf_fallback_repo)
                if self.rank == 0:
                    print(f"✓ Loaded generation config from {hf_fallback_repo}")
            except Exception as hf_e:
                if self.rank == 0:
                    print(f"Warning: Failed to load generation config from {hf_fallback_repo}: {hf_e}")
                self.generation_config = GenerationConfig()
    
        self.model.generation_config = self.generation_config

    def evaluate(
        self,
        eval_dataset_path: Union[str, List[str], List[List[str]]],
        audio_col: str = "source",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        batch_size: int = 1,
        beam_size: int = 5,
        max_samples: Optional[int] = None,
        stage: str = "",
        global_step: int = 0,
        target_lang: str = "vie",
    ) -> Dict[str, Union[float, Dict[str, float]]]:
        """
        Run evaluation on a dataset.
        Handles FSDP logic correctly to avoid deadlocks.

        Args:
            target_lang: Output language for generation — "vie" (Vietnamese) or "eng" (English).
                         Audio input is unchanged (e.g. Bahnar speech from audio_col).
        """
        target_lang = target_lang.replace("__", "").lower()
        if target_lang not in ("vie", "eng"):
            raise ValueError(f"target_lang must be 'vie' or 'eng', got {target_lang!r}")
        pivot_lang = "eng" if target_lang == "vie" else "vie"
        ref_batch_key = "raw_vie" if target_lang == "vie" else "raw_eng"

        # Handle grouped evaluation: each inner list is evaluated independently.
        if isinstance(eval_dataset_path, list) and eval_dataset_path:
            is_nested = all(isinstance(item, list) for item in eval_dataset_path)
            is_flat = all(isinstance(item, str) for item in eval_dataset_path)
            if is_nested:
                grouped_metrics: Dict[str, Dict[str, float]] = {}
                for group_idx, dataset_group in enumerate(eval_dataset_path):
                    group_key = f"group_{group_idx}"
                    group_stage = f"{stage}_{group_key}" if stage else group_key
                    if self.rank == 0:
                        print(f"\nRunning grouped evaluation for {group_key}: {dataset_group}")
                    grouped_metrics[group_key] = self.evaluate(
                        eval_dataset_path=dataset_group,
                        audio_col=audio_col,
                        vie_col=vie_col,
                        eng_col=eng_col,
                        batch_size=batch_size,
                        beam_size=beam_size,
                        max_samples=max_samples,
                        stage=group_stage,
                        global_step=global_step,
                        target_lang=target_lang,
                    )
                return grouped_metrics
            if not is_flat:
                raise ValueError(
                    "eval_dataset_path must be str, List[str], or List[List[str]] without mixed element types."
                )

        # 1. Log start
        if self.rank == 0:
            print(f"\n{'='*70}")
            lang_label = "Vietnamese" if target_lang == "vie" else "English"
            print(f"EVALUATION ({lang_label}) - Stage {stage}, Step {global_step}")
            print(f"Dataset: {eval_dataset_path} | Beam size: {beam_size} | tgt_lang: {target_lang}")
            print(f"{'='*70}")

        eval_dataset = ViBaSpeechToTextDataset(
            excel_path=eval_dataset_path,
            audio_col=audio_col,
            vie_col=vie_col,
            eng_col=eng_col,
            target_sr=16000,
            mono=True,
            use_augmentation=False,
            use_cache=False,
            processor=self.processor,
            max_audio_length=None,
            max_text_length=getattr(self.config, 'max_text_length', None),
        )
        
        if max_samples is not None and max_samples < len(eval_dataset):
            eval_dataset.df = eval_dataset.df.head(max_samples)
            if self.rank == 0: print(f"Limiting evaluation to {max_samples} samples")

        data_collator = DataCollatorSpeechToText(
            feature_extractor=self.feature_extractor,
            processor=self.processor,
            padding=True,
            pad_to_multiple_of=8,
            target_language=target_lang,
            pivot_language=pivot_lang,
            config=self.config,
        )
        
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
            num_workers=os.cpu_count() or 4,
            pin_memory=True,
            prefetch_factor=os.cpu_count() or 4,
        )

        # 3. FSDP Context Setup
        is_fsdp = isinstance(self.model, (FSDP, FullyShardedDataParallel))
        
        # IMPORTANT: This context must be entered by ALL ranks to prevent deadlock
        if is_fsdp:
            # recurse=True: recursively summon all modules
            # writeback=False: do not update the sharded params (read-only for eval)
            eval_context = FullyShardedDataParallel.summon_full_params(
                self.model, recurse=True, writeback=False
            )
        else:
            eval_context = nullcontext()

        predictions = []
        references = []
        # Evaluation Loop inside FSDP Context
        with eval_context:
            # Sync check
            if is_fsdp and self.rank == 0:
                print("[Rank 0] Model weights summoned successfully. Starting generation loop.")

            # Only Rank 0 performs the generation to keep things simple
            if self.rank == 0:
                self.model.eval()
                
                with torch.no_grad():
                    for batch in tqdm(eval_dataloader, desc="Evaluating"):
                        # Move to GPU
                        audio_features = batch["audio_input_features"].cuda()
                        audio_attention_mask = batch.get("audio_attention_mask")
                        if audio_attention_mask is not None:
                            audio_attention_mask = audio_attention_mask.cuda()

                        # Handle References
                        raw_ref_batch = batch[ref_batch_key]
                        if not isinstance(raw_ref_batch, list):
                            raw_ref_batch = [raw_ref_batch]
                        references.extend(raw_ref_batch)

                        # Generation Arguments
                        generation_kwargs = {
                            "input_features": audio_features,
                            "attention_mask": audio_attention_mask,
                            "tgt_lang": target_lang,
                            "num_beams": beam_size,
                            "generation_config": self.generation_config,
                            "return_dict_in_generate": True,
                        }

                        try:
                            generation_output = self.model.generate(**generation_kwargs)
                            
                            if not hasattr(generation_output, "sequences"):
                                raise TypeError(
                                    "Expected generation output with `sequences`. "
                                    "Please use return_dict_in_generate=True with a compatible Transformers version."
                                )

                            generated_ids = generation_output.sequences

                            if generated_ids.dim() == 1:
                                generated_ids = generated_ids.unsqueeze(0)
                            decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
                            predictions.extend(decoded)
                                
                        except Exception as e:
                            print(f"Gen Error: {e}")
                            traceback.print_exc()
                            batch_actual_size = len(raw_ref_batch)
                            predictions.extend([""] * batch_actual_size)
            
            else:
                # Other ranks wait here implicitly.
                # They must stay in this context until rank 0 is done.
                pass
            
            # 5. Synchronization Barrier
            # Crucial: Ensures no rank exits the context manager (which reshards weights)
            # until Rank 0 has finished all batches.
            if dist.is_available() and dist.is_initialized():
                dist.barrier()

        # 6. Post-processing (Outside FSDP context)
        self.model.train() # Return to train mode
        
        metrics: Dict[str, float] = {}
        if self.rank == 0:
            # Safety check for length mismatch
            if len(predictions) != len(references):
                print(f"Warning: Length mismatch preds={len(predictions)}, refs={len(references)}")
                min_len = min(len(predictions), len(references))
                predictions = predictions[:min_len]
                references = references[:min_len]

            # Calculate and Save
            metrics = self._calculate_metrics(predictions, references)
            self._log_evaluation_results(metrics, stage, global_step)
            self._save_predictions(
                predictions,
                references,
                eval_dataset_path,
                stage,
                global_step,
                metrics=metrics,
            )
        
        # Sync return
        if dist.is_available() and dist.is_initialized():
            metrics_list = [metrics if self.rank == 0 else None]
            dist.broadcast_object_list(metrics_list, src=0)
            metrics = metrics_list[0] or {}
            dist.barrier()
            
        return metrics

    def _calculate_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU-1 to BLEU-4 and chrF++ scores using sacrebleu."""
        metrics = {}
        
        list_of_references = [references]
        
        use_lowercase = getattr(self.config, "lowercase", False)
        bleu = sacrebleu.corpus_bleu(predictions, list_of_references, lowercase=use_lowercase)
            
        metrics['bleu'] = float(bleu.score) / 100.0 
        metrics['bleu-1'] = float(bleu.precisions[0]) / 100.0
        metrics['bleu-2'] = float(bleu.precisions[1]) / 100.0
        metrics['bleu-3'] = float(bleu.precisions[2]) / 100.0
        metrics['bleu-4'] = float(bleu.precisions[3]) / 100.0

        chrf_plus = sacrebleu.corpus_chrf(predictions, list_of_references, word_order=2)
        metrics['chrf_plus'] = float(chrf_plus.score) / 100.0
        return metrics

    def _log_evaluation_results(self, metrics: Dict[str, float], stage: str, step: int):
        """Log results to console."""
        print(f"\n{'='*70}")
        print(f"EVALUATION RESULTS - Stage {stage}, Step {step}")
        print(f"{'='*70}")
        for metric, score in metrics.items():
            print(f"{metric.upper()}: {score*100:.2f}")
        print(f"{'='*70}\n")

    def _save_predictions(
        self,
        predictions: List[str],
        references: List[str],
        dataset_path: Union[str, List[str]],
        stage: str,
        step: int,
        metrics: Optional[Dict[str, float]] = None,
    ):
        """Save detailed predictions to JSON."""
        output_dir = os.path.join(self.config.output_dir, "predictions")
        os.makedirs(output_dir, exist_ok=True)

        stage_tag = str(stage)
        step_suffix = f"_step{step}"
        if stage_tag.endswith(step_suffix):
            stage_tag = stage_tag[:-len(step_suffix)]

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        output_json_file = os.path.join(
            output_dir, f"stage{stage_tag}_step{step}_{timestamp}.json"
        )

        results = [
            {"reference": reference, "prediction": prediction}
            for reference, prediction in zip(references, predictions)
        ]
        
        detailed_results = {
            "dataset_path": dataset_path,
            "stage": stage,
            "step": step,
            "metrics": metrics or {},
            "num_sentences": len(results),
            "results": results,
        }
        with open(output_json_file, "w", encoding="utf-8") as f:
            json.dump(detailed_results, f, ensure_ascii=False, indent=2)

        print(f"Detailed predictions saved to: {output_json_file}")