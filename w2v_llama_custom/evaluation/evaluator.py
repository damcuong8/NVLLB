"""Evaluation utilities for computing metrics."""

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm
from typing import Dict, List, Optional
import logging


class Evaluator:
    """Evaluator for S2TT models.
    
    Computes validation loss and optionally BLEU/chrF if beam search is provided.
    """
    
    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        dataloader: DataLoader,
        device: torch.device,
        tokenizer: any,
        beam_search_generator: Optional[any] = None,
        logger: Optional[logging.Logger] = None,
    ):
        self.model = model
        self.criterion = criterion
        self.dataloader = dataloader
        self.device = device
        self.tokenizer = tokenizer
        self.beam_search_generator = beam_search_generator
        self.logger = logger or logging.getLogger(__name__)
    
    @torch.no_grad()
    def evaluate(self) -> Dict[str, float]:
        """Run evaluation on validation set.
        
        Returns:
            Dict of metrics (loss, BLEU, chrF, etc.)
        """
        self.model.eval()
        self.criterion.eval()
        
        total_loss = 0.0
        num_batches = 0
        
        all_hypotheses = []
        all_references = []
        
        for batch in tqdm(self.dataloader, desc="Evaluating", disable=False):
            batch = self._move_batch_to_device(batch)
            
            # Compute loss
            loss_dict = self.criterion(self.model, batch)
            loss = loss_dict['loss']
            total_loss += loss.item()
            num_batches += 1
            
            # Generate hypotheses if beam search available
            if self.beam_search_generator is not None:
                try:
                    # Generate
                    hyp_seqs, hyp_lens = self.beam_search_generator.generate_hypotheses(
                        decoder_context_inputs=None,  # Model will compute
                        decoder_context_seq_lens=None,
                        audio_embeddings=None,  # Model will compute
                        batch=batch,
                    )
                    
                    # Decode hypotheses
                    text_decoder = self.tokenizer.create_decoder(skip_special_tokens=True)
                    for i in range(len(hyp_seqs)):
                        hyp_tokens = hyp_seqs[i][:hyp_lens[i]]
                        hyp_text = text_decoder(hyp_tokens)
                        all_hypotheses.append(hyp_text)
                    
                    # Get references
                    if hasattr(batch, 'example') and 'target_text' in batch.example:
                        all_references.extend(batch.example['target_text'])
                except Exception as e:
                    self.logger.warning(f"Beam search generation failed: {e}")
        
        # Compute average loss
        avg_loss = total_loss / max(num_batches, 1)
        
        metrics = {'loss': avg_loss}
        
        # Compute BLEU if we have hypotheses
        if all_hypotheses and all_references and len(all_hypotheses) == len(all_references):
            try:
                bleu_score = self._compute_bleu(all_hypotheses, all_references)
                metrics['bleu'] = bleu_score
                
                chrf_score = self._compute_chrf(all_hypotheses, all_references)
                metrics['chrf'] = chrf_score
            except Exception as e:
                self.logger.warning(f"Failed to compute BLEU/chrF: {e}")
        
        return metrics
    
    def _compute_bleu(self, hypotheses: List[str], references: List[str]) -> float:
        """Compute BLEU score using sacrebleu."""
        try:
            import sacrebleu
            # sacrebleu expects ref_streams as list of reference corpora
            refs = [references]
            bleu = sacrebleu.corpus_bleu(hypotheses, refs)
            return bleu.score
        except ImportError:
            self.logger.warning("sacrebleu not installed, skipping BLEU computation")
            return 0.0
    
    def _compute_chrf(self, hypotheses: List[str], references: List[str]) -> float:
        """Compute chrF score using sacrebleu."""
        try:
            import sacrebleu
            refs = [references]
            # chrF++ (word_order=2)
            chrf = sacrebleu.corpus_chrf(hypotheses, refs, word_order=2)
            return chrf.score
        except ImportError:
            return 0.0
    
    def _move_batch_to_device(self, batch):
        """Move batch to device."""
        if hasattr(batch, 'seqs'):
            batch.seqs = batch.seqs.to(self.device)
            batch.seq_lens = batch.seq_lens.to(self.device)
        if hasattr(batch, 'target_seqs'):
            batch.target_seqs = batch.target_seqs.to(self.device)
            batch.target_seq_lens = batch.target_seq_lens.to(self.device)
        return batch
