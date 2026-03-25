"""Beam search wrapper for evaluation."""

from omnilingual_asr.models.wav2vec2_llama.beamsearch import (
    Wav2Vec2LlamaBeamSearchSeq2SeqGenerator,
)
from omnilingual_asr.models.wav2vec2_llama.config import Wav2Vec2LlamaBeamSearchConfig


def create_beam_search_generator(
    model,
    beam_size: int = 5,
    max_generation_length: int = 256,
    length_norm: bool = True,
    compression_window: int = 0,
    compression_threshold: float = 4.0,
):
    """Create beam search generator for evaluation.
    
    Uses Meta's Wav2Vec2LlamaBeamSearchSeq2SeqGenerator.
    
    Args:
        model: Wav2Vec2LlamaModel
        beam_size: Beam size
        max_generation_length: Max tokens to generate
        length_norm: Apply length normalization
        compression_window: Early stopping window
        compression_threshold: Early stopping threshold
        
    Returns:
        Beam search generator
    """
    # Create beam search config
    beam_config = Wav2Vec2LlamaBeamSearchConfig(
        nbest=beam_size,
        length_norm=length_norm,
        compression_window=compression_window,
        compression_threshold=compression_threshold,
    )
    
    # Override model's beam search config
    model.beam_search_config = beam_config
    
    # Override max generation length if needed
    if max_generation_length is not None:
        model.max_generation_length = max_generation_length
    
    # Get streaming config from model (or use default)
    streaming_config = getattr(model, 'streaming_config', None)
    
    # Create beam search generator
    generator = Wav2Vec2LlamaBeamSearchSeq2SeqGenerator(
        model=model,
        config=beam_config,
        streaming_config=streaming_config,
    )
    
    return generator
