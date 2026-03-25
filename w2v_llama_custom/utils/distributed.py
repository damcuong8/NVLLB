"""Distributed training utilities."""

import os
import torch
import torch.distributed as dist


def setup_distributed():
    """Setup distributed training (for torchrun/DDP/FSDP).
    
    Returns:
        (rank, world_size, device)
    """
    if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
        # torchrun sets these env vars
        rank = int(os.environ['RANK'])
        world_size = int(os.environ['WORLD_SIZE'])
        local_rank = int(os.environ['LOCAL_RANK'])
    else:
        # Single process
        rank = 0
        world_size = 1
        local_rank = 0
    
    if world_size > 1:
        # Initialize process group
        dist.init_process_group(backend='nccl')
        torch.cuda.set_device(local_rank)
    
    device = torch.device(f'cuda:{local_rank}' if torch.cuda.is_available() else 'cpu')
    
    return rank, world_size, device


def is_main_process(rank: int = None) -> bool:
    """Check if this is the main process (rank 0)."""
    if rank is not None:
        return rank == 0
    if dist.is_initialized():
        return dist.get_rank() == 0
    return True


def cleanup_distributed():
    """Cleanup distributed training."""
    if dist.is_initialized():
        dist.destroy_process_group()


def barrier():
    """Synchronize all processes."""
    if dist.is_initialized():
        dist.barrier()


def all_reduce(tensor: torch.Tensor, op=dist.ReduceOp.SUM):
    """All-reduce a tensor across processes."""
    if dist.is_initialized():
        dist.all_reduce(tensor, op=op)
    return tensor
