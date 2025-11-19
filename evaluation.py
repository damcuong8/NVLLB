"""
Evaluation module for Speech-to-Text model
Supports BLEU-1 to BLEU-4 with beam search decoding
"""

import os
import sys
import logging
import copy
from typing import Dict, List, Optional
from tqdm import tqdm

import torch
import pandas as pd
from torch.utils.data import DataLoader

from datasets import ViBaSpeechToTextDataset, DataCollatorSpeechToText
from transformers import AutoProcessor, SeamlessM4TFeatureExtractor, GenerationConfig

try:
    from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
    import nltk
    NLTK_AVAILABLE = True
    # Download required NLTK data
    try:
        nltk.data.find('tokenizers/punkt')
    except LookupError:
        nltk.download('punkt', quiet=True)
except ImportError:
    NLTK_AVAILABLE = False
    print("Warning: NLTK not available. Install with: pip install nltk")


class Evaluator:
    """
    Evaluator for Speech-to-Text model with BLEU metrics.
    
    Args:
        model: The model to evaluate
        processor: Text processor
        feature_extractor: Audio feature extractor
        config: Training configuration
        rank: Process rank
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
        
        # Load generation config from local model path
        local_model_path = getattr(config, 'model_name_or_path', 'hf_models/X-Text-seamless-m4t-v2-large')
        
        try:
            self.generation_config = GenerationConfig.from_pretrained(local_model_path)
            print(f"✓ Loaded generation config from {local_model_path}")
        except Exception as e:
            print(f"Warning: Failed to load generation config from {local_model_path}: {e}")
            # Fallback to HuggingFace
            try:
                self.generation_config = GenerationConfig.from_pretrained("facebook/seamless-m4t-v2-large")
                print("✓ Loaded generation config from HuggingFace")
            except Exception as e2:
                print(f"Warning: Failed to load from HuggingFace: {e2}, using defaults")
                self.generation_config = GenerationConfig()
        
        # Update with our defaults
        self.generation_config.max_length = 512
        self.generation_config.decoder_start_token_id = int(3)  # Ensure int type
        
        # Check and log language mapping
        if hasattr(self.generation_config, 'text_decoder_lang_to_code_id'):
            vie_code = self.generation_config.text_decoder_lang_to_code_id.get('vie', None)
            # Ensure all values are int
            if isinstance(self.generation_config.text_decoder_lang_to_code_id, dict):
                self.generation_config.text_decoder_lang_to_code_id = {
                    k: int(v) if v is not None else v 
                    for k, v in self.generation_config.text_decoder_lang_to_code_id.items()
                }
            print(f"✓ text_decoder_lang_to_code_id found: vie -> {vie_code}")
        else:
            # Add language mapping if not present
            self.generation_config.text_decoder_lang_to_code_id = {
                "vie": 256094,  # vie_Latn language token
            }
            print("Added text_decoder_lang_to_code_id to generation config")
        
        # Always assign our generation config to model to ensure it has text_decoder_lang_to_code_id
        # This ensures consistency and that the model always has the required attributes
        self.model.generation_config = self.generation_config
        print("✓ Assigned generation_config to model (ensures text_decoder_lang_to_code_id is present)")

        # Check if embedding and lm_head weights are tied (identical)
        print("[DEBUG] About to check embedding/lm_head weights...")
        self._check_embedding_lm_head_tied()
        print("[DEBUG] Finished checking embedding/lm_head weights")
        
        if not NLTK_AVAILABLE:
            print("Warning: NLTK not available, BLEU scores will not be computed")
    
    def _check_embedding_lm_head_tied(self):
        """Check if embedding and lm_head weights are identical (tied)"""
        print("\n[CHECK] Checking if embedding and lm_head weights are tied...")
        try:
            # Get embedding weights
            if not hasattr(self.model, 'text_decoder'):
                print("[CHECK] Warning: Model does not have text_decoder attribute")
                return
            
            if not hasattr(self.model.text_decoder, 'embed_tokens'):
                print("[CHECK] Warning: text_decoder does not have embed_tokens attribute")
                return
            
            embed_tokens = self.model.text_decoder.embed_tokens
            print(f"[CHECK] Found embed_tokens: {type(embed_tokens)}")
            
            # Handle SeamlessM4Tv2ScaledWordEmbedding which wraps the actual embedding
            if hasattr(embed_tokens, 'weight'):
                embed_weight = embed_tokens.weight
                print(f"[CHECK] Found embedding weight: shape={embed_weight.shape}, dtype={embed_weight.dtype}")
            elif hasattr(embed_tokens, 'embed_tokens') and hasattr(embed_tokens.embed_tokens, 'weight'):
                embed_weight = embed_tokens.embed_tokens.weight
                print(f"[CHECK] Found embedding weight (nested): shape={embed_weight.shape}, dtype={embed_weight.dtype}")
            else:
                print("[CHECK] Warning: Could not find embedding weights")
                print(f"[CHECK] embed_tokens attributes: {dir(embed_tokens)}")
                return
            
            # Get lm_head weights
            if not hasattr(self.model, 'lm_head'):
                print("[CHECK] Warning: Model does not have lm_head attribute")
                return
            
            lm_head_weight = self.model.lm_head.weight
            print(f"[CHECK] Found lm_head weight: shape={lm_head_weight.shape}, dtype={lm_head_weight.dtype}")
            
            # Check if they are the same object (tied weights)
            if embed_weight is lm_head_weight:
                print("[CHECK] ✓ Embedding and lm_head weights are TIED (same object reference)")
                print(f"[CHECK]   Same object ID: {id(embed_weight)} == {id(lm_head_weight)}")
                return
            
            print(f"[CHECK] Different object IDs: {id(embed_weight)} != {id(lm_head_weight)}")
            
            # Check if they have the same shape
            if embed_weight.shape != lm_head_weight.shape:
                print(f"[CHECK] ✗ Shape mismatch: Embedding {embed_weight.shape} != lm_head {lm_head_weight.shape}")
                return
            
            # Check if values are identical
            print("[CHECK] Comparing weight values...")
            if torch.equal(embed_weight, lm_head_weight):
                print("[CHECK] ✓ Embedding and lm_head weights are IDENTICAL (same values, different objects)")
            else:
                # Calculate difference
                print("[CHECK] Calculating differences...")
                diff = torch.abs(embed_weight - lm_head_weight)
                max_diff = torch.max(diff).item()
                mean_diff = torch.mean(diff).item()
                print(f"[CHECK] ✗ Embedding and lm_head weights are DIFFERENT")
                print(f"[CHECK]   Max difference: {max_diff:.6f}")
                print(f"[CHECK]   Mean difference: {mean_diff:.6f}")
                print(f"[CHECK]   Embedding shape: {embed_weight.shape}")
                print(f"[CHECK]   LM head shape: {lm_head_weight.shape}")
                
        except Exception as e:
            print(f"[CHECK] Error checking embedding/lm_head weights: {e}")
            import traceback
            traceback.print_exc()
        print("[CHECK] Finished checking embedding/lm_head weights\n")
    
    def evaluate(
        self,
        eval_dataset_path: str,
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
        
        Args:
            eval_dataset_path: Path to evaluation CSV file
            audio_col: Column name for audio paths
            vi_col: Column name for Vietnamese reference text
            en_col: Column name for English text
            batch_size: Batch size for evaluation (typically 1 for beam search)
            beam_size: Beam size for beam search decoding
            max_samples: Maximum number of samples to evaluate (None for all)
            stage: Current training stage
            global_step: Current global step
            
        Returns:
            Dictionary with BLEU-1 to BLEU-4 scores
        """
        if self.rank != 0:
            return {}  # Only evaluate on rank 0
        
        print(f"\n{'='*70}")
        print(f"EVALUATION - Stage {stage}, Step {global_step}")
        print(f"{'='*70}")
        print(f"Dataset: {eval_dataset_path}")
        print(f"Beam size: {beam_size}")
        
        # Create evaluation dataset
        eval_dataset = ViBaSpeechToTextDataset(
            excel_path=eval_dataset_path,
            audio_col=audio_col,
            vie_col=vie_col,
            eng_col=eng_col,
            target_sr=16000,
            mono=True,
            augment_fn=None,
            use_cache=False,
            processor=self.processor,
            max_audio_length=getattr(self.config, 'max_audio_length', None),
            max_text_length=getattr(self.config, 'max_text_length', None),
        )
        
        # Limit samples if requested
        if max_samples is not None and max_samples < len(eval_dataset):
            print(f"Limiting evaluation to {max_samples} samples")
            eval_dataset.df = eval_dataset.df.head(max_samples)
        
        # Create dataloader
        data_collator = DataCollatorSpeechToText(
            feature_extractor=self.feature_extractor,
            processor=self.processor,
            padding=True,
            pad_to_multiple_of=8,
            target_language="vie",
            pivot_language="eng"
        )

        label_ignore_index = getattr(data_collator, "ignore_index", -100)
        
        eval_dataloader = DataLoader(
            eval_dataset,
            batch_size=batch_size,
            shuffle=False,
            collate_fn=data_collator,
            num_workers=0,  # Single process for evaluation
            pin_memory=True,
        )
        
        # Set model to eval mode
        self.model.eval()
        
        predictions = []
        references = []
        
        print(f"Evaluating {len(eval_dataset)} samples...")
        
        with torch.no_grad():
            for batch in tqdm(eval_dataloader, desc="Evaluating", disable=self.rank != 0):
                # Move batch to device
                audio_features = batch["audio_input_features"].cuda()
                audio_attention_mask = batch.get("audio_attention_mask")
                if audio_attention_mask is not None:
                    audio_attention_mask = audio_attention_mask.cuda()
                
                # Get reference texts (handle batch_size > 1)
                raw_vie_batch = batch["raw_vie"]
                if not isinstance(raw_vie_batch, list):
                    raw_vie_batch = [raw_vie_batch]
                
                labels_batch = batch.get("labels")
                if labels_batch is not None:
                    labels_batch = labels_batch.cpu()

                # Process each sample in batch
                batch_size_actual = audio_features.shape[0]
                print(f"[EVAL] Processing batch with {batch_size_actual} samples")

                for i in range(batch_size_actual):
                    print(f"[EVAL] Processing sample {i}/{batch_size_actual}")

                    # Get reference text for this sample
                    ref_text = raw_vie_batch[i] if i < len(raw_vie_batch) else ""
                    references.append(ref_text)
                    print(f"[EVAL] Reference text length: {len(ref_text)}")

                    # Retrieve reference token IDs directly from batch labels
                    ref_token_ids = []
                    if labels_batch is not None and i < labels_batch.size(0):
                        ref_token_ids = labels_batch[i].tolist()
                        if label_ignore_index is not None:
                            ref_token_ids = [tok for tok in ref_token_ids if tok != label_ignore_index]

                    print(f"[EVAL] BEFORE EVALUATION - Sample {i}:")
                    print(f"  Reference token_ids: {ref_token_ids}")
                    print(f"  Reference text: {ref_text}")

                    # Generate using model.generate() with beam search
                    try:
                        # Extract single sample from batch
                        audio_feat_single = audio_features[i:i+1]
                        audio_mask_single = audio_attention_mask[i:i+1] if audio_attention_mask is not None else None
                        
                        print(f"[EVAL] About to call model.generate()")
                        print(f"[EVAL] audio_feat_single.shape = {audio_feat_single.shape}")
                        
                        # Use model.generate() with beam search
                        # Parameters can be passed directly via kwargs (will override generation_config)
                        # Reference: test_transformers_inference_dataloader.py and speech2text_model_v2.py
                        generated_ids = self.model.generate(
                            input_features=audio_feat_single,
                            attention_mask=audio_mask_single,
                            tgt_lang="vie",  # Target language: Vietnamese (required for SeamlessM4Tv2)
                            num_beams=beam_size,  # Beam size for beam search
                            max_length=512,  # Maximum generation length
                            generation_config=self.generation_config,  # Base generation config
                        )
                        
                        print(f"[EVAL] Generation succeeded, generated_ids.shape = {generated_ids.shape}")
                        
                        # Decode prediction
                        # generated_ids shape: (batch_size, seq_len) - take first (and only) batch item
                        if generated_ids.dim() == 2:
                            pred_text = self.processor.decode(generated_ids[0], skip_special_tokens=True)
                            pred_token_ids = generated_ids[0].tolist()
                        else:
                            pred_text = self.processor.decode(generated_ids, skip_special_tokens=True)
                            pred_token_ids = generated_ids.tolist()
                        
                        # Print prediction after evaluation
                        print(f"[EVAL] AFTER EVALUATION - Sample {i}:")
                        print(f"  Prediction token_ids: {pred_token_ids}")
                        print(f"  Prediction text: {pred_text}")
                        
                        predictions.append(pred_text)
                        
                    except Exception as e:
                        import traceback
                        error_trace = traceback.format_exc()
                        print(f"Warning: Generation failed for sample {i}: {e}")
                        print(f"[EVAL] Full traceback for sample {i}:")
                        print(error_trace)
                        predictions.append("")
        
        # Calculate BLEU scores
        bleu_scores = self._calculate_bleu_scores(predictions, references)
        
        # Log results
        self._log_evaluation_results(bleu_scores, stage, global_step)
        
        # Save predictions to file
        self._save_predictions(predictions, references, eval_dataset_path, stage, global_step)
        
        # Set model back to train mode
        self.model.train()
        
        return bleu_scores
    
    
    def _calculate_bleu_scores(
        self,
        predictions: List[str],
        references: List[str],
    ) -> Dict[str, float]:
        """
        Calculate BLEU-1 to BLEU-4 scores.
        
        Args:
            predictions: List of predicted texts
            references: List of reference texts
            
        Returns:
            Dictionary with BLEU scores
        """
        if not NLTK_AVAILABLE:
            return {
                "bleu-1": 0.0,
                "bleu-2": 0.0,
                "bleu-3": 0.0,
                "bleu-4": 0.0,
            }
        
        bleu_scores = {
            "bleu-1": [],
            "bleu-2": [],
            "bleu-3": [],
            "bleu-4": [],
        }
        
        smoothing = SmoothingFunction().method1
        
        for pred, ref in zip(predictions, references):
            # Tokenize (simple whitespace tokenization)
            pred_tokens = pred.split()
            ref_tokens = [ref.split()]  # BLEU expects list of references
            
            # Calculate BLEU-n for n=1,2,3,4
            for n in range(1, 5):
                weights = tuple([1.0/n] * n + [0.0] * (4-n))
                try:
                    score = sentence_bleu(
                        ref_tokens,
                        pred_tokens,
                        weights=weights,
                        smoothing_function=smoothing
                    )
                    bleu_scores[f"bleu-{n}"].append(score)
                except:
                    bleu_scores[f"bleu-{n}"].append(0.0)
        
        # Average scores
        avg_bleu_scores = {
            k: sum(v) / len(v) if len(v) > 0 else 0.0
            for k, v in bleu_scores.items()
        }
        
        return avg_bleu_scores
    
    def _log_evaluation_results(
        self,
        bleu_scores: Dict[str, float],
        stage: str,
        global_step: int,
    ):
        """Log evaluation results"""
        print(f"\n{'='*70}")
        print(f"EVALUATION RESULTS - Stage {stage}, Step {global_step}")
        print(f"{'='*70}")
        for metric, score in bleu_scores.items():
            print(f"{metric.upper()}: {score*100:.2f}")
        print(f"{'='*70}\n")
        
    def _save_predictions(
        self,
        predictions: List[str],
        references: List[str],
        dataset_path: str,
        stage: str,
        global_step: int,
    ):
        """Save predictions to CSV file"""
        output_dir = os.path.join(self.config.output_dir, "predictions")
        os.makedirs(output_dir, exist_ok=True)
        
        output_file = os.path.join(
            output_dir,
            f"predictions_stage{stage}_step{global_step}.csv"
        )
        
        df = pd.DataFrame({
            "reference": references,
            "prediction": predictions,
        })
        
        df.to_csv(output_file, index=False, encoding='utf-8')
        print(f"Predictions saved to: {output_file}")

