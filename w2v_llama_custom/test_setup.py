#!/usr/bin/env python3
"""Quick test script to verify setup and config."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from config.model_config import load_config


def test_config_loading():
    """Test that config loads correctly."""
    print("Testing config loading...")
    config = load_config("config/train_config.yaml")
    print(f"✓ Config loaded successfully")
    print(f"  Model: {config.model.name}")
    print(f"  Train manifest: {config.data.train_manifest}")
    print(f"  Batch size: {config.data.batch_size}")
    print(f"  Learning rate: {config.training.optimizer.lr}")
    print(f"  FSDP enabled: {config.fsdp.enabled}")
    print()


def test_imports():
    """Test that all imports work."""
    print("Testing imports...")
    try:
        from model.model_loader import load_model_and_tokenizer
        print("✓ model_loader")
        
        from model.criterion import create_criterion
        print("✓ criterion")
        
        from data.dataset import S2TTManifestDataset
        print("✓ dataset")
        
        from data.collator import S2TTCollator
        print("✓ collator")
        
        from training.optimizer import create_optimizer, create_lr_scheduler
        print("✓ optimizer")
        
        from training.trainer import Trainer
        print("✓ trainer")
        
        from training.fsdp_wrapper import wrap_model_with_fsdp
        print("✓ fsdp_wrapper")
        
        from evaluation.beam_search import create_beam_search_generator
        print("✓ beam_search")
        
        from utils.distributed import setup_distributed
        print("✓ distributed")
        
        print()
        print("✓ All imports successful!")
        
    except ImportError as e:
        print(f"✗ Import failed: {e}")
        return False
    
    return True


def main():
    print("=" * 60)
    print("Testing w2v_llama_custom setup")
    print("=" * 60)
    print()
    
    test_config_loading()
    
    if test_imports():
        print()
        print("=" * 60)
        print("✓ All tests passed! Ready to train.")
        print("=" * 60)
        print()
        print("To start training:")
        print("  Single GPU:  python train.py --config config/train_config.yaml")
        print("  Multi-GPU:   torchrun --nproc_per_node=2 train.py --config config/train_config.yaml")
    else:
        print()
        print("✗ Some tests failed. Please check dependencies.")
        sys.exit(1)


if __name__ == "__main__":
    main()
