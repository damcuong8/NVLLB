"""
Evaluation module for Speech-to-Text model
Supports BLEU-1 to BLEU-4 with beam search decoding.
Fixed for FSDP/Distributed training to prevent deadlock.
"""

import os
import sys
import logging
import copy
import traceback
from typing import Dict, List, Optional, Union
from tqdm import tqdm
from contextlib import nullcontext

import torch
import pandas as pd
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
        local_model_path = getattr(self.config, 'model_name_or_path', 'hf_models/X-Text-seamless-m4t-v2-large')
        
        try:
            self.generation_config = GenerationConfig.from_pretrained(local_model_path)
            if self.rank == 0: print(f"✓ Loaded generation config from {local_model_path}")
        except Exception as e:
            if self.rank == 0: print(f"Warning: Failed to load generation config from {local_model_path}: {e}")
            try:
                self.generation_config = GenerationConfig.from_pretrained("facebook/seamless-m4t-v2-large")
                if self.rank == 0: print("✓ Loaded generation config from HuggingFace")
            except Exception:
                self.generation_config = GenerationConfig()
    
        # Bind config to model
        self.model.generation_config = self.generation_config

    def evaluate(
        self,
        eval_dataset_path: Union[str, List[str]],
        audio_col: str = "source",
        vie_col: str = "Tiếng Việt",
        eng_col: str = "Tiếng Anh",
        batch_size: int = 1,
        beam_size: int = 5,
        max_samples: Optional[int] = None,
        stage: str = "",
        global_step: int = 0,
    ) -> Dict[str, float]:
        """
        Run evaluation on a dataset.
        Handles FSDP logic correctly to avoid deadlocks.
        """
        # 1. Log start
        if self.rank == 0:
            print(f"\n{'='*70}")
            print(f"EVALUATION - Stage {stage}, Step {global_step}")
            print(f"Dataset: {eval_dataset_path} | Beam size: {beam_size}")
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
            target_language="vie",
            pivot_language="eng",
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
        bleu_scores = {}

        # 4. Critical Section: Evaluation Loop inside FSDP Context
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
                        raw_vie_batch = batch["raw_vie"]
                        if not isinstance(raw_vie_batch, list): raw_vie_batch = [raw_vie_batch]
                        references.extend(raw_vie_batch)

                        # Generation Arguments
                        generation_kwargs = {
                            "input_features": audio_features,
                            "attention_mask": audio_attention_mask,
                            "tgt_lang": "vie",
                            "num_beams": beam_size,
                            "generation_config": self.generation_config,
                            "output_scores": True,
                            "return_dict_in_generate": True,
                        }

                        try:
                            # Run generation
                            generation_output = self.model.generate(**generation_kwargs)
                            
                            # Extract generated_ids from output
                            if hasattr(generation_output, 'sequences'):
                                generated_ids = generation_output.sequences
                                scores = generation_output.scores  # List of tensors, one per step
                            else:
                                # Fallback for old format
                                generated_ids = generation_output
                                scores = None
                            
                            # Decode
                            if generated_ids.dim() == 2:
                                decoded = self.processor.batch_decode(generated_ids, skip_special_tokens=True)
                                predictions.extend(decoded)
                                predicted_text_sample = decoded[0] if len(decoded) > 0 else ""
                            else:
                                decoded = self.processor.decode(generated_ids, skip_special_tokens=True)
                                predictions.append(decoded)
                                predicted_text_sample = decoded
                            
                            # Print token predictions and probabilities for first 3 tokens
                            if scores is not None and len(scores) > 0:
                                print(f"\n{'='*70}")
                                print(f"TOKEN PREDICTIONS - Sample {len(predictions)}")
                                print(f"{'='*70}")

                                # Get actual predicted tokens from generated_ids
                                if generated_ids.dim() == 2:
                                    actual_predicted_tokens = generated_ids[0].cpu().tolist()  # First batch, first beam
                                else:
                                    actual_predicted_tokens = generated_ids.cpu().tolist()
                                
                                # Process first 3 tokens (or fewer if available)
                                num_tokens_to_show = min(3, len(scores), len(actual_predicted_tokens))
                                
                                for step_idx in range(num_tokens_to_show):
                                    step_scores = scores[step_idx]  # Shape: (batch_size * num_beams, vocab_size) for beam search
                                    
                                    # Get the actual predicted token from generated_ids first
                                    # Note: step_idx+1 because step_idx=0 corresponds to the first generated token
                                    # (generated_ids may include special tokens at the start)
                                    if step_idx + 1 < len(actual_predicted_tokens):
                                        predicted_token_id = actual_predicted_tokens[step_idx + 1]
                                    else:
                                        predicted_token_id = None
                                    
                                    # Handle different score shapes
                                    if step_scores.dim() == 2:
                                        # For beam search: (batch_size * num_beams, vocab_size)
                                        # We need to find which beam the predicted token came from
                                        # For now, aggregate scores across all beams by taking max probability per token
                                        # This gives us the best probability for each token across all beams
                                        batch_size_actual = step_scores.shape[0] // beam_size if beam_size > 1 else step_scores.shape[0]
                                        
                                        # Take first batch item
                                        if batch_size_actual > 1:
                                            # Multiple batches, take first batch
                                            step_scores_batch = step_scores[:beam_size]  # First batch's beams
                                        else:
                                            step_scores_batch = step_scores  # All beams (single batch)
                                        
                                        # Convert to probabilities for all beams
                                        probs_all_beams = torch.softmax(step_scores_batch, dim=-1)  # (num_beams, vocab_size)
                                        
                                        # Take max probability across beams for each token (best probability for each token)
                                        probs = torch.max(probs_all_beams, dim=0)[0]  # (vocab_size,)
                                        
                                        # If we have predicted_token_id, try to find its probability from the beam that selected it
                                        if predicted_token_id is not None:
                                            # Find which beam has the highest probability for this token
                                            token_probs_per_beam = probs_all_beams[:, predicted_token_id]  # (num_beams,)
                                            best_beam_idx = torch.argmax(token_probs_per_beam).item()
                                            predicted_prob = probs_all_beams[best_beam_idx, predicted_token_id].item()
                                        else:
                                            predicted_prob = 0.0
                                        
                                        # Move to CPU if needed
                                        probs = probs.cpu()
                                        
                                    elif step_scores.dim() == 1:
                                        # Already 1D (greedy decoding)
                                        if step_scores.is_cuda:
                                            step_scores = step_scores.cpu()
                                        probs = torch.softmax(step_scores, dim=-1)
                                        
                                        if predicted_token_id is not None:
                                            predicted_prob = probs[predicted_token_id].item()
                                        else:
                                            predicted_prob = 0.0
                                    else:
                                        # Unexpected shape, skip
                                        print(f"  Warning: Unexpected score shape {step_scores.shape} at step {step_idx}")
                                        continue
                                    
                                    # Fallback: if predicted_token_id is None, use highest probability token
                                    if predicted_token_id is None:
                                        top_k_temp = min(1, probs.size(-1))
                                        top_probs_temp, top_indices_temp = torch.topk(probs, k=top_k_temp, dim=-1)
                                        predicted_token_id = top_indices_temp[0].item()
                                        predicted_prob = top_probs_temp[0].item()
                                
                                print(f"{'='*70}\n")
                                
                        except Exception as e:
                            print(f"Gen Error: {e}")
                            traceback.print_exc()
                            # Add empty strings to keep lists aligned
                            batch_actual_size = len(raw_vie_batch)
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
            self._save_predictions(predictions, references, eval_dataset_path, stage, global_step)
        
        # Sync return
        if dist.is_available() and dist.is_initialized():
            dist.barrier()
            
        return metrics

    def _calculate_metrics(self, predictions: List[str], references: List[str]) -> Dict[str, float]:
        """Calculate BLEU-1 to BLEU-4 and chrF++ scores using sacrebleu."""
        metrics = {}
        
        # Prepare references for sacrebleu: list of reference corpora
        list_of_references = [references]
        
        # Calculate BLEU using corpus_bleu (one call instead of loop)
        try:
            bleu = sacrebleu.corpus_bleu(predictions, list_of_references)
            
            # Extract BLEU scores from precisions
            # BLEU-4 is the main score, BLEU-1 to BLEU-4 are precisions
            metrics['bleu'] = float(bleu.score) / 100.0  # Main BLEU-4 score
            metrics['bleu-1'] = float(bleu.precisions[0]) / 100.0
            metrics['bleu-2'] = float(bleu.precisions[1]) / 100.0
            metrics['bleu-3'] = float(bleu.precisions[2]) / 100.0
            metrics['bleu-4'] = float(bleu.precisions[3]) / 100.0
        except Exception as e:
            if self.rank == 0:
                print(f"BLEU Error: {e}")
            metrics['bleu'] = 0.0
            for n in range(1, 5):
                metrics[f"bleu-{n}"] = 0.0
        
        # Calculate chrF++ using sacrebleu
        try:
            chrf_plus = sacrebleu.corpus_chrf(predictions, list_of_references, word_order=2)
            # chrF++ score is already in 0-100 scale, convert to 0-1 scale
            metrics['chrf_plus'] = float(chrf_plus.score) / 100.0
        except Exception as e:
            if self.rank == 0:
                print(f"chrF++ Error: {e}")
            metrics['chrf_plus'] = 0.0
        
        return metrics

    def _log_evaluation_results(self, metrics: Dict[str, float], stage: str, step: int):
        """Log results to console."""
        print(f"\n{'='*70}")
        print(f"EVALUATION RESULTS - Stage {stage}, Step {step}")
        print(f"{'='*70}")
        for metric, score in metrics.items():
            print(f"{metric.upper()}: {score*100:.2f}")
        print(f"{'='*70}\n")

    def _save_predictions(self, predictions: List[str], references: List[str], dataset_path: Union[str, List[str]], stage: str, step: int):
        """Save predictions to CSV."""
        try:
            output_dir = os.path.join(self.config.output_dir, "predictions")
            os.makedirs(output_dir, exist_ok=True)

            if isinstance(dataset_path, list):
                if len(dataset_path) == 1:
                    dataset_tag = os.path.splitext(os.path.basename(dataset_path[0]))[0]
                else:
                    dataset_tag = f"combined_{len(dataset_path)}files"
            else:
                dataset_tag = os.path.splitext(os.path.basename(dataset_path))[0]
            stage_tag = str(stage)
            step_suffix = f"_step{step}"
            # Avoid duplicated "..._stepX_stepX" in filename when stage already includes step.
            if stage_tag.endswith(step_suffix):
                stage_tag = stage_tag[:-len(step_suffix)]

            output_file = os.path.join(
                output_dir, f"preds_{dataset_tag}_stage{stage_tag}_step{step}.csv"
            )
            
            df = pd.DataFrame({
                "reference": references,
                "prediction": predictions,
            })
            df.to_csv(output_file, index=False, encoding='utf-8')
            print(f"Predictions saved to: {output_file}")
        except Exception as e:
            print(f"Error saving predictions: {e}")