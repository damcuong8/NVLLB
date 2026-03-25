"""Checkpoint saving and loading."""

import torch
import json
from pathlib import Path
from typing import Dict, Any, Optional, List
import shutil


class CheckpointManager:
    """Manages saving and loading of training checkpoints."""
    
    def __init__(
        self,
        checkpoint_dir: str,
        keep_last_n: int = 3,
        keep_best_n: int = 2,
        save_model_only: bool = False,
    ):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        
        self.keep_last_n = keep_last_n
        self.keep_best_n = keep_best_n
        self.save_model_only = save_model_only
        
        self.last_checkpoints: List[Path] = []
        self.best_checkpoints: List[tuple] = []  # (score, path)
    
    def save_checkpoint(
        self,
        model: torch.nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: Any,
        step: int,
        epoch: int,
        best_metric: Optional[float] = None,
        metrics: Optional[Dict[str, float]] = None,
        is_best: bool = False,
    ) -> Path:
        """Save a checkpoint.
        
        Args:
            model: Model to save
            optimizer: Optimizer state
            scheduler: LR scheduler state
            step: Current training step
            epoch: Current epoch
            best_metric: Best validation metric so far
            metrics: Current metrics dict
            is_best: Whether this is the best checkpoint
            
        Returns:
            Path to saved checkpoint
        """
        checkpoint_name = f"checkpoint_step_{step}.pt"
        checkpoint_path = self.checkpoint_dir / checkpoint_name
        
        # Prepare checkpoint dict
        if self.save_model_only:
            checkpoint = {
                'step': step,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'best_metric': best_metric,
                'metrics': metrics or {},
            }
        else:
            checkpoint = {
                'step': step,
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict() if scheduler is not None else None,
                'best_metric': best_metric,
                'metrics': metrics or {},
            }
        
        # Save
        torch.save(checkpoint, checkpoint_path)
        print(f"Saved checkpoint: {checkpoint_path}")
        
        # Track last checkpoints
        self.last_checkpoints.append(checkpoint_path)
        
        # Remove old checkpoints (keep last N)
        if len(self.last_checkpoints) > self.keep_last_n:
            old_ckpt = self.last_checkpoints.pop(0)
            # Only delete if not in best checkpoints
            if not any(old_ckpt == p for _, p in self.best_checkpoints):
                if old_ckpt.exists():
                    old_ckpt.unlink()
                    print(f"Removed old checkpoint: {old_ckpt}")
        
        # Track best checkpoints
        if is_best and best_metric is not None:
            self.best_checkpoints.append((best_metric, checkpoint_path))
            self.best_checkpoints.sort(reverse=True, key=lambda x: x[0])
            
            # Remove worst best checkpoints (keep best N)
            if len(self.best_checkpoints) > self.keep_best_n:
                _, old_best = self.best_checkpoints.pop()
                # Only delete if not in last checkpoints
                if old_best not in self.last_checkpoints:
                    if old_best.exists():
                        old_best.unlink()
                        print(f"Removed old best checkpoint: {old_best}")
        
        # Save a "latest" symlink for easy resume
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        if latest_path.exists():
            latest_path.unlink()
        shutil.copy(checkpoint_path, latest_path)
        
        return checkpoint_path
    
    def load_checkpoint(
        self,
        checkpoint_path: str,
        model: torch.nn.Module,
        optimizer: Optional[torch.optim.Optimizer] = None,
        scheduler: Optional[Any] = None,
    ) -> Dict[str, Any]:
        """Load a checkpoint.
        
        Args:
            checkpoint_path: Path to checkpoint file
            model: Model to load state into
            optimizer: Optimizer to load state into (optional)
            scheduler: Scheduler to load state into (optional)
            
        Returns:
            Checkpoint metadata (step, epoch, metrics, etc.)
        """
        checkpoint_path = Path(checkpoint_path)
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        print(f"Loading checkpoint: {checkpoint_path}")
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        # Load model state
        model.load_state_dict(checkpoint['model_state_dict'])
        
        # Load optimizer state
        if optimizer is not None and 'optimizer_state_dict' in checkpoint:
            optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        
        # Load scheduler state
        if scheduler is not None and checkpoint.get('scheduler_state_dict') is not None:
            scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        metadata = {
            'step': checkpoint.get('step', 0),
            'epoch': checkpoint.get('epoch', 0),
            'best_metric': checkpoint.get('best_metric'),
            'metrics': checkpoint.get('metrics', {}),
        }
        
        print(f"Loaded checkpoint from step {metadata['step']}, epoch {metadata['epoch']}")
        return metadata
    
    def find_latest_checkpoint(self) -> Optional[Path]:
        """Find the latest checkpoint in the directory."""
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        if latest_path.exists():
            return latest_path
        
        # Find by step number
        checkpoints = list(self.checkpoint_dir.glob("checkpoint_step_*.pt"))
        if not checkpoints:
            return None
        
        # Sort by step number
        checkpoints.sort(key=lambda p: int(p.stem.split('_')[-1]))
        return checkpoints[-1]
