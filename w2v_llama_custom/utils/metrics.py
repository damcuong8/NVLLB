"""Metrics computation utilities."""

from typing import List, Dict


def compute_bleu(hypotheses: List[str], references: List[str]) -> float:
    """Compute corpus BLEU using sacrebleu (1 reference per hypothesis)."""
    try:
        import sacrebleu

        # sacrebleu expects ref_streams as list of reference corpora.
        # Single reference per hypothesis => [references]
        refs = [references]
        bleu = sacrebleu.corpus_bleu(hypotheses, refs)
        return bleu.score
    except ImportError:
        print("Install sacrebleu: pip install sacrebleu")
        return 0.0


def compute_chrf(hypotheses: List[str], references: List[str]) -> float:
    """Compute corpus chrF++ using sacrebleu (Popović 2017)."""
    try:
        import sacrebleu

        refs = [references]
        # chrF++: character n-grams + word n-grams (word_order=2)
        chrf = sacrebleu.corpus_chrf(hypotheses, refs, word_order=2)
        return chrf.score
    except ImportError:
        return 0.0


def compute_wer(hypotheses: List[str], references: List[str]) -> float:
    """Compute Word Error Rate using jiwer.
    
    Args:
        hypotheses: List of generated texts
        references: List of reference texts
        
    Returns:
        WER as percentage (0-100)
    """
    try:
        import jiwer
        wer = jiwer.wer(references, hypotheses)
        return wer * 100.0
    except ImportError:
        print("Warning: jiwer not installed. Install with: pip install jiwer")
        return 0.0


def compute_cer(hypotheses: List[str], references: List[str]) -> float:
    """Compute Character Error Rate using jiwer.
    
    Args:
        hypotheses: List of generated texts
        references: List of reference texts
        
    Returns:
        CER as percentage (0-100)
    """
    try:
        import jiwer
        cer = jiwer.cer(references, hypotheses)
        return cer * 100.0
    except ImportError:
        return 0.0


def compute_all_metrics(hypotheses: List[str], references: List[str]) -> Dict[str, float]:
    """Compute all available metrics.
    
    Args:
        hypotheses: List of generated texts
        references: List of reference texts
        
    Returns:
        Dict of metric name -> score
    """
    metrics: Dict[str, float] = {}

    # BLEU and per-n-gram precisions using sacrebleu
    try:
        import sacrebleu

        refs = [references]
        bleu = sacrebleu.corpus_bleu(hypotheses, refs)
        metrics["bleu"] = bleu.score

        # bleu.precisions is a list of n-gram precisions [p1, p2, p3, p4]
        for i, p in enumerate(bleu.precisions, start=1):
            metrics[f"bleu{i}"] = p

        # chrF++: character n-grams + word n-grams (word_order=2)
        chrf = sacrebleu.corpus_chrf(hypotheses, refs, word_order=2)
        metrics["chrf"] = chrf.score
    except ImportError:
        metrics["bleu"] = 0.0
        metrics["chrf"] = 0.0

    # Error rates (WER / CER) using jiwer
    metrics["wer"] = compute_wer(hypotheses, references)
    metrics["cer"] = compute_cer(hypotheses, references)

    return metrics
