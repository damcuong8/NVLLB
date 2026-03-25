#!/usr/bin/env python3
"""
Script để tokenize toàn bộ dataset và phân tích thống kê về độ dài tokens.
Giúp phát hiện các samples quá dài và hiểu phân phối độ dài của data.
"""

import json
import numpy as np
from pathlib import Path
from collections import defaultdict
from tqdm import tqdm
import torch
from unsloth import FastLanguageModel
from dataset import BidirectionalDataset


def load_model_and_tokenizer(config_path: str = "config.json"):
    """Load model và tokenizer từ config"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    model_config = config["model"]
    model_name = model_config["model_name"]
    max_seq_length = model_config["max_seq_length"]
    dtype_str = model_config.get("dtype", "float32")
    
    dtype_map = {
        "float32": torch.float32,
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
    }
    dtype = dtype_map.get(dtype_str, torch.float32)
    
    print(f"📦 Loading model: {model_name}")
    print(f"   Max sequence length: {max_seq_length}")
    print(f"   Dtype: {dtype}")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        device_map=None,
        load_in_4bit=False,
        load_in_8bit=False,
    )
    
    print("✅ Model loaded successfully!\n")
    return model, tokenizer, max_seq_length, config


def analyze_token_stats(dataset, tokenizer, max_seq_length, max_samples=None):
    """
    Tokenize tất cả samples và tính toán thống kê
    
    Args:
        dataset: BidirectionalDataset instance
        tokenizer: Tokenizer instance
        max_seq_length: Max sequence length từ config
        max_samples: Giới hạn số samples để phân tích (None = tất cả)
    """
    print("🔄 Tokenizing dataset...")
    
    # Thu thập stats
    prompt_lengths = []
    combined_lengths = []
    src_lengths = []
    tgt_lengths = []
    
    # Lưu các samples dài nhất để kiểm tra
    longest_samples = []
    
    # Stats theo direction
    stats_by_direction = defaultdict(lambda: {
        'prompt_lengths': [],
        'combined_lengths': [],
        'src_lengths': [],
        'tgt_lengths': []
    })
    
    num_samples = len(dataset) if max_samples is None else min(max_samples, len(dataset))
    
    for idx in tqdm(range(num_samples), desc="Processing"):
        try:
            sample = dataset[idx]
            
            # Lấy độ dài từ sample
            combined_len = len(sample["input_ids"])
            prompt_len = sample["prompt_len"]
            
            # Tokenize riêng src và tgt để so sánh
            src_text = sample["src_text"]
            tgt_text = sample["tgt_text"]
            src_ids = tokenizer(src_text, add_special_tokens=False)["input_ids"]
            tgt_ids = tokenizer(tgt_text, add_special_tokens=False)["input_ids"]
            
            # Xác định direction
            direction = "vi2en" if idx < dataset.real_len else "en2vi"
            
            # Lưu stats
            prompt_lengths.append(prompt_len)
            combined_lengths.append(combined_len)
            src_lengths.append(len(src_ids))
            tgt_lengths.append(len(tgt_ids))
            
            stats_by_direction[direction]['prompt_lengths'].append(prompt_len)
            stats_by_direction[direction]['combined_lengths'].append(combined_len)
            stats_by_direction[direction]['src_lengths'].append(len(src_ids))
            stats_by_direction[direction]['tgt_lengths'].append(len(tgt_ids))
            
            # Lưu các samples dài nhất
            longest_samples.append({
                'idx': idx,
                'direction': direction,
                'combined_len': combined_len,
                'prompt_len': prompt_len,
                'src_len': len(src_ids),
                'tgt_len': len(tgt_ids),
                'src_text': src_text[:200] + "..." if len(src_text) > 200 else src_text,
                'tgt_text': tgt_text[:200] + "..." if len(tgt_text) > 200 else tgt_text,
            })
            
        except Exception as e:
            print(f"\n⚠️ Error processing sample {idx}: {e}")
            continue
    
    # Sắp xếp để tìm các samples dài nhất
    longest_samples.sort(key=lambda x: x['combined_len'], reverse=True)
    
    return {
        'prompt_lengths': np.array(prompt_lengths),
        'combined_lengths': np.array(combined_lengths),
        'src_lengths': np.array(src_lengths),
        'tgt_lengths': np.array(tgt_lengths),
        'longest_samples': longest_samples[:20],  # Top 20 dài nhất
        'stats_by_direction': stats_by_direction,
    }


def print_stats(stats, max_seq_length):
    """In thống kê chi tiết"""
    prompt_lens = stats['prompt_lengths']
    combined_lens = stats['combined_lengths']
    src_lens = stats['src_lengths']
    tgt_lens = stats['tgt_lengths']
    
    print("\n" + "="*80)
    print("📊 THỐNG KÊ TỔNG QUAN")
    print("="*80)
    
    print(f"\n{'Metric':<30} {'Value':<20} {'Note':<30}")
    print("-"*80)
    
    # Combined lengths (quan trọng nhất)
    print(f"{'Combined (prompt+target)':<30} {'':<20} {'':<30}")
    print(f"  {'Min':<28} {combined_lens.min():<20}")
    print(f"  {'Max':<28} {combined_lens.max():<20} {'⚠️ Vượt quá max_seq_length!' if combined_lens.max() > max_seq_length else ''}")
    print(f"  {'Mean':<28} {combined_lens.mean():<20.2f}")
    print(f"  {'Median':<28} {np.median(combined_lens):<20.2f}")
    print(f"  {'Std':<28} {combined_lens.std():<20.2f}")
    print(f"  {'P95':<28} {np.percentile(combined_lens, 95):<20.2f}")
    print(f"  {'P99':<28} {np.percentile(combined_lens, 99):<20.2f}")
    print(f"  {'Samples > max_seq_length':<28} {(combined_lens > max_seq_length).sum():<20} ({(combined_lens > max_seq_length).mean()*100:.2f}%)")
    
    print(f"\n{'Prompt lengths':<30} {'':<20} {'':<30}")
    print(f"  {'Min':<28} {prompt_lens.min():<20}")
    print(f"  {'Max':<28} {prompt_lens.max():<20}")
    print(f"  {'Mean':<28} {prompt_lens.mean():<20.2f}")
    print(f"  {'Median':<28} {np.median(prompt_lens):<20.2f}")
    print(f"  {'Std':<28} {prompt_lens.std():<20.2f}")
    
    print(f"\n{'Source text lengths':<30} {'':<20} {'':<30}")
    print(f"  {'Min':<28} {src_lens.min():<20}")
    print(f"  {'Max':<28} {src_lens.max():<20}")
    print(f"  {'Mean':<28} {src_lens.mean():<20.2f}")
    print(f"  {'Median':<28} {np.median(src_lens):<20.2f}")
    
    print(f"\n{'Target text lengths':<30} {'':<20} {'':<30}")
    print(f"  {'Min':<28} {tgt_lens.min():<20}")
    print(f"  {'Max':<28} {tgt_lens.max():<20}")
    print(f"  {'Mean':<28} {tgt_lens.mean():<20.2f}")
    print(f"  {'Median':<28} {np.median(tgt_lens):<20.2f}")
    
    # Stats theo direction
    print("\n" + "="*80)
    print("📊 THỐNG KÊ THEO HƯỚNG DỊCH")
    print("="*80)
    
    for direction, dir_stats in stats['stats_by_direction'].items():
        print(f"\n{direction.upper()}:")
        combined = np.array(dir_stats['combined_lengths'])
        print(f"  Combined length - Max: {combined.max()}, Mean: {combined.mean():.2f}, Median: {np.median(combined):.2f}")
        print(f"  Samples > max_seq_length: {(combined > max_seq_length).sum()} ({(combined > max_seq_length).mean()*100:.2f}%)")
    
    # Top samples dài nhất
    print("\n" + "="*80)
    print("🔝 TOP 10 SAMPLES DÀI NHẤT")
    print("="*80)
    
    for i, sample in enumerate(stats['longest_samples'][:10], 1):
        print(f"\n{i}. Index: {sample['idx']}, Direction: {sample['direction']}")
        print(f"   Combined length: {sample['combined_len']} tokens")
        print(f"   Prompt length: {sample['prompt_len']} tokens")
        print(f"   Source length: {sample['src_len']} tokens")
        print(f"   Target length: {sample['tgt_len']} tokens")
        print(f"   Source text: {sample['src_text']}")
        print(f"   Target text: {sample['tgt_text']}")
        if sample['combined_len'] > max_seq_length:
            print(f"   ⚠️ VƯỢT QUÁ max_seq_length ({max_seq_length})!")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Analyze token statistics of dataset")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    parser.add_argument("--max-samples", type=int, default=None, help="Max number of samples to analyze (None = all)")
    parser.add_argument("--dataset", type=str, choices=["train", "val", "both"], default="train", 
                       help="Which dataset to analyze")
    
    args = parser.parse_args()
    
    # Load model và tokenizer
    model, tokenizer, max_seq_length, config = load_model_and_tokenizer(args.config)
    
    # Load dataset
    data_config = config["data"]
    
    datasets_to_analyze = []
    if args.dataset in ["train", "both"]:
        print("📂 Loading training dataset...")
        train_dataset = BidirectionalDataset(
            data_config["train_vi_file"],
            data_config["train_en_file"],
            tokenizer
        )
        datasets_to_analyze.append(("Train", train_dataset))
    
    if args.dataset in ["val", "both"]:
        print("📂 Loading validation dataset...")
        val_dataset = BidirectionalDataset(
            data_config["val_vi_file"],
            data_config["val_en_file"],
            tokenizer
        )
        datasets_to_analyze.append(("Val", val_dataset))
    
    # Phân tích từng dataset
    for dataset_name, dataset in datasets_to_analyze:
        print(f"\n{'='*80}")
        print(f"📊 PHÂN TÍCH DATASET: {dataset_name.upper()}")
        print(f"{'='*80}")
        print(f"Total samples: {len(dataset)}")
        print(f"Real pairs: {dataset.real_len}")
        
        stats = analyze_token_stats(dataset, tokenizer, max_seq_length, args.max_samples)
        print_stats(stats, max_seq_length)
    
    print("\n✅ Phân tích hoàn tất!")


if __name__ == "__main__":
    main()

