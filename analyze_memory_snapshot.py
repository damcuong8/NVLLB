#!/usr/bin/env python3
"""
Memory Snapshot Analyzer for debugging CUDA OOM errors.

Usage:
    python analyze_memory_snapshot.py oom_snapshot_step_XXX.pickle
"""

import sys
import pickle
import torch


def analyze_memory_snapshot(snapshot_file):
    """Analyze a memory snapshot saved during OOM"""
    print(f"Analyzing memory snapshot: {snapshot_file}")
    print("="*70)
    
    try:
        # Try to load and analyze snapshot
        # Note: This requires torch>=2.1 with memory profiling enabled
        torch.cuda.memory._load_snapshot(snapshot_file)
        
        # Get memory stats
        print("\n📊 Memory Statistics:")
        print(torch.cuda.memory_summary())
        
        # Get memory stats in detail
        stats = torch.cuda.memory_stats()
        
        print("\n📈 Detailed Memory Stats:")
        print(f"  Allocated bytes: {stats.get('allocated_bytes.all.current', 0) / 1024**3:.2f} GB")
        print(f"  Reserved bytes: {stats.get('reserved_bytes.all.current', 0) / 1024**3:.2f} GB")
        print(f"  Active bytes: {stats.get('active_bytes.all.current', 0) / 1024**3:.2f} GB")
        print(f"  Inactive split bytes: {stats.get('inactive_split_bytes.all.current', 0) / 1024**3:.2f} GB")
        
        print(f"\n  Num allocations: {stats.get('allocation.all.current', 0)}")
        print(f"  Num frees: {stats.get('free_calls.all.current', 0)}")
        print(f"  Num OOM: {stats.get('num_ooms', 0)}")
        
        print("\n💡 Recommendations:")
        
        allocated_gb = stats.get('allocated_bytes.all.current', 0) / 1024**3
        reserved_gb = stats.get('reserved_bytes.all.current', 0) / 1024**3
        fragmentation = (reserved_gb - allocated_gb) / reserved_gb * 100 if reserved_gb > 0 else 0
        
        if fragmentation > 20:
            print(f"  ⚠️  High memory fragmentation ({fragmentation:.1f}%)")
            print("     → Set PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True")
        
        if allocated_gb > 40:
            print(f"  ⚠️  High memory usage ({allocated_gb:.1f} GB)")
            print("     → Reduce batch size")
            print("     → Enable gradient checkpointing")
            print("     → Use FSDP with CPU offload")
        
        num_allocs = stats.get('allocation.all.current', 0)
        if num_allocs > 10000:
            print(f"  ⚠️  Many allocations ({num_allocs})")
            print("     → Consider using torch.no_grad() where possible")
            print("     → Use inplace operations")
        
    except Exception as e:
        print(f"❌ Error analyzing snapshot: {e}")
        print("\nTo enable memory profiling, add this at the start of your training script:")
        print("  torch.cuda.memory._record_memory_history(enabled=True)")
        return
    
    print("\n" + "="*70)
    print("Analysis complete!")


def main():
    if len(sys.argv) < 2:
        print("Usage: python analyze_memory_snapshot.py <snapshot_file.pickle>")
        sys.exit(1)
    
    snapshot_file = sys.argv[1]
    analyze_memory_snapshot(snapshot_file)


if __name__ == "__main__":
    main()

