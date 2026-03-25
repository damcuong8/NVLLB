#!/usr/bin/env python3
"""
Script test để in ra các prompt được tạo từ BidirectionalDataset
"""

import torch
from unsloth import FastLanguageModel
from dataset import BidirectionalDataset, QwenChatCollator


def test_dataset_prompts(
    model_path: str = "unsloth/Qwen3-1.7B",
    vi_file: str = "./vlsp-dataset-dedup/public_test.vi.txt",
    en_file: str = "./vlsp-dataset-dedup/public_test.en.txt",
    num_samples: int = 5,
    max_seq_length: int = 2048
):
    """
    Test và in ra các prompt từ dataset
    
    Args:
        model_path: Đường dẫn đến model hoặc checkpoint để load tokenizer
        vi_file: Đường dẫn đến file tiếng Việt
        en_file: Đường dẫn đến file tiếng Anh
        num_samples: Số lượng samples để in ra
        max_seq_length: Độ dài tối đa của sequence
    """
    print("="*70)
    print("🧪 TEST DATASET PROMPTS")
    print("="*70)
    
    # Load tokenizer
    print(f"\n📦 Đang load tokenizer từ: {model_path}")
    _, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_path,
        max_seq_length=max_seq_length,
        dtype=torch.bfloat16,
    )
    print("✅ Tokenizer đã sẵn sàng\n")
    
    # Tạo dataset
    print(f"📂 Đang load dataset...")
    print(f"   - Vietnamese file: {vi_file}")
    print(f"   - English file: {en_file}")
    
    dataset = BidirectionalDataset(
        vi_path=vi_file,
        eng_path=en_file,
        tokenizer=tokenizer,
        enable_thinking=False,
        max_seq_length=max_seq_length
    )
    
    print(f"✅ Dataset đã sẵn sàng")
    print(f"   - Tổng số pairs: {dataset.real_len}")
    print(f"   - Tổng số samples (bidirectional): {len(dataset)}")
    print(f"   - Samples vi2en: 0 -> {dataset.real_len - 1}")
    print(f"   - Samples en2vi: {dataset.real_len} -> {len(dataset) - 1}\n")
    
    # Tạo collator để test labels
    collator = QwenChatCollator(
        tokenizer=tokenizer,
        pad_to_multiple_of=8,
        max_seq_length=max_seq_length
    )
    print("✅ Collator đã sẵn sàng\n")
    
    # In ra các prompt mẫu
    print("="*70)
    print(f"📝 IN RA {num_samples} PROMPTS MẪU")
    print("="*70)
    
    # Test vi2en (idx < real_len)
    print(f"\n{'='*70}")
    print("🇻🇳 -> 🇬🇧 VI2EN SAMPLES")
    print("="*70)
    for i in range(min(num_samples, dataset.real_len)):
        sample = dataset[i]
        prompt = dataset._build_prompt(sample['src_text'], "vi2en")
        target_text = sample['tgt_text'] + tokenizer.eos_token
        full_prompt = prompt + target_text
        
        # Tạo labels từ collator (single sample batch)
        batch = collator([sample])
        labels = batch['labels'][0]  # Lấy labels của sample đầu tiên
        input_ids = batch['input_ids'][0]
        
        # Decode để hiển thị
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)['input_ids']
        target_tokens = tokenizer(target_text, add_special_tokens=False)['input_ids']
        
        print(f"\n[Sample {i+1}/{num_samples}]")
        print("-" * 70)
        print(f"📌 Direction: vi2en")
        print(f"📌 Index: {i}")
        print(f"\n📥 Source (Vietnamese):")
        print(f"   {sample['src_text']}")
        print(f"\n📤 Target (English):")
        print(f"   {sample['tgt_text']}")
        print(f"\n💬 Prompt Only:")
        print("-" * 70)
        print(prompt)
        print("-" * 70)
        print(f"📊 Prompt length: {len(prompt)} characters")
        print(f"📊 Prompt tokens: {len(prompt_tokens)}")
        print(f"\n🔗 Full Prompt (Prompt + Target):")
        print("-" * 70)
        print(full_prompt)
        print("-" * 70)
        print(f"📊 Full prompt length: {len(full_prompt)} characters")
        print(f"📊 Full prompt tokens: {len(input_ids)} (after padding/truncation)")
        print(f"📊 Prompt len (from dataset): {sample['prompt_len']}")
        print(f"\n🏷️  Labels:")
        print("-" * 70)
        print(f"   Labels shape: {labels.shape}")
        print(f"   Labels (first 50 tokens): {labels[:50].tolist()}")
        print(f"   Prompt positions (masked with -100): 0 -> {sample['prompt_len']-1}")
        print(f"   Target positions (actual token ids): {sample['prompt_len']} -> {len(input_ids)-1}")
        print(f"   Number of -100 (masked): {(labels == -100).sum().item()}")
        print(f"   Number of valid labels: {(labels != -100).sum().item()}")
        
        # Hiển thị một phần labels để minh họa
        if len(labels) > sample['prompt_len']:
            print(f"\n   Example labels around prompt/target boundary:")
            start = max(0, sample['prompt_len'] - 5)
            end = min(len(labels), sample['prompt_len'] + 10)
            print(f"   Indices {start}->{end-1}: {labels[start:end].tolist()}")
            decoded_example = tokenizer.decode(labels[start:end][labels[start:end] != -100], skip_special_tokens=False)
            print(f"   Decoded (non-masked): {decoded_example}")
    
    # Test en2vi (idx >= real_len)
    print(f"\n\n{'='*70}")
    print("🇬🇧 -> 🇻🇳 EN2VI SAMPLES")
    print("="*70)
    for i in range(dataset.real_len, min(dataset.real_len + num_samples, len(dataset))):
        sample = dataset[i]
        prompt = dataset._build_prompt(sample['src_text'], "en2vi")
        target_text = sample['tgt_text'] + tokenizer.eos_token
        full_prompt = prompt + target_text
        
        # Tạo labels từ collator (single sample batch)
        batch = collator([sample])
        labels = batch['labels'][0]  # Lấy labels của sample đầu tiên
        input_ids = batch['input_ids'][0]
        
        # Decode để hiển thị
        prompt_tokens = tokenizer(prompt, add_special_tokens=False)['input_ids']
        target_tokens = tokenizer(target_text, add_special_tokens=False)['input_ids']
        
        idx_in_range = i - dataset.real_len
        print(f"\n[Sample {idx_in_range+1}/{num_samples}]")
        print("-" * 70)
        print(f"📌 Direction: en2vi")
        print(f"📌 Index: {i}")
        print(f"\n📥 Source (English):")
        print(f"   {sample['src_text']}")
        print(f"\n📤 Target (Vietnamese):")
        print(f"   {sample['tgt_text']}")
        print(f"\n💬 Prompt Only:")
        print("-" * 70)
        print(prompt)
        print("-" * 70)
        print(f"📊 Prompt length: {len(prompt)} characters")
        print(f"📊 Prompt tokens: {len(prompt_tokens)}")
        print(f"\n🔗 Full Prompt (Prompt + Target):")
        print("-" * 70)
        print(full_prompt)
        print("-" * 70)
        print(f"📊 Full prompt length: {len(full_prompt)} characters")
        print(f"📊 Full prompt tokens: {len(input_ids)} (after padding/truncation)")
        print(f"📊 Prompt len (from dataset): {sample['prompt_len']}")
        print(f"\n🏷️  Labels:")
        print("-" * 70)
        print(f"   Labels shape: {labels.shape}")
        print(f"   Labels (first 50 tokens): {labels[:50].tolist()}")
        print(f"   Prompt positions (masked with -100): 0 -> {sample['prompt_len']-1}")
        print(f"   Target positions (actual token ids): {sample['prompt_len']} -> {len(input_ids)-1}")
        print(f"   Number of -100 (masked): {(labels == -100).sum().item()}")
        print(f"   Number of valid labels: {(labels != -100).sum().item()}")
        
        # Hiển thị một phần labels để minh họa
        if len(labels) > sample['prompt_len']:
            print(f"\n   Example labels around prompt/target boundary:")
            start = max(0, sample['prompt_len'] - 5)
            end = min(len(labels), sample['prompt_len'] + 10)
            print(f"   Indices {start}->{end-1}: {labels[start:end].tolist()}")
            decoded_example = tokenizer.decode(labels[start:end][labels[start:end] != -100], skip_special_tokens=False)
            print(f"   Decoded (non-masked): {decoded_example}")
    
    # In ra thông tin về system prompt và instruction
    print(f"\n\n{'='*70}")
    print("⚙️  DATASET CONFIGURATION")
    print("="*70)
    print(f"\n📋 System Prompt:")
    print(f"   {dataset.system_prompt}")
    print(f"\n📋 Instruction (vi2en):")
    print(f"   {dataset.instruction['vi2en']}")
    print(f"\n📋 Instruction (en2vi):")
    print(f"   {dataset.instruction['en2vi']}")
    
    print(f"\n\n{'='*70}")
    print("✅ HOÀN THÀNH TEST")
    print("="*70)


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Test và in ra prompts từ BidirectionalDataset")
    parser.add_argument(
        "--model_path",
        type=str,
        default="unsloth/Qwen3-1.7B",
        help="Đường dẫn đến model hoặc checkpoint để load tokenizer"
    )
    parser.add_argument(
        "--vi_file",
        type=str,
        default="./vlsp-dataset-dedup/public_test.vi.txt",
        help="Đường dẫn đến file tiếng Việt"
    )
    parser.add_argument(
        "--en_file",
        type=str,
        default="./vlsp-dataset-dedup/public_test.en.txt",
        help="Đường dẫn đến file tiếng Anh"
    )
    parser.add_argument(
        "--num_samples",
        type=int,
        default=5,
        help="Số lượng samples để in ra"
    )
    parser.add_argument(
        "--max_seq_length",
        type=int,
        default=2048,
        help="Độ dài tối đa của sequence"
    )
    
    args = parser.parse_args()
    
    test_dataset_prompts(
        model_path=args.model_path,
        vi_file=args.vi_file,
        en_file=args.en_file,
        num_samples=args.num_samples,
        max_seq_length=args.max_seq_length
    )

