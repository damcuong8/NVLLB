#!/usr/bin/env python3
"""
Script để test giới hạn độ dài sequence với batch size 128 trước khi OOM.
Test với forward pass và backward pass giống như training thực tế.
"""

import json
import torch
import torch.nn as nn
from pathlib import Path
from unsloth import FastLanguageModel
import gc


def get_gpu_memory():
    """Lấy thông tin GPU memory"""
    if torch.cuda.is_available():
        return {
            'allocated': torch.cuda.memory_allocated() / 1024**3,  # GB
            'reserved': torch.cuda.memory_reserved() / 1024**3,   # GB
            'max_allocated': torch.cuda.max_memory_allocated() / 1024**3,  # GB
        }
    return None


def clear_gpu_memory():
    """Xóa GPU memory cache"""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()


def load_model_and_tokenizer(config_path: str = "config.json"):
    """Load model và tokenizer từ config giống như training"""
    with open(config_path, 'r', encoding='utf-8') as f:
        config = json.load(f)
    
    model_config = config["model"]
    lora_config = config["lora"]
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
    print(f"   Batch size: 128")
    
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_name,
        max_seq_length=max_seq_length,
        dtype=dtype,
        device_map=None,
        load_in_4bit=False,
        load_in_8bit=False,
    )
    
    print("\n   Cấu hình LoRA adapters...")
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_config["lora_r"],
        target_modules=lora_config["target_modules"],
        lora_alpha=lora_config["lora_alpha"],
        lora_dropout=lora_config["lora_dropout"],
        bias=lora_config["bias"],
        use_gradient_checkpointing=lora_config["use_gradient_checkpointing"],
        random_state=lora_config["random_state"],
        use_rslora=lora_config["use_rslora"],
        loftq_config=lora_config["loftq_config"],
    )
    
    model = model.cuda()
    model.train()  # Set to training mode
    
    print("   ✅ Model loaded!")
    return model, tokenizer


def create_fake_batch(tokenizer, batch_size=128, seq_length=512, device='cuda'):
    """
    Tạo fake batch với độ dài sequence cố định
    
    Args:
        tokenizer: Tokenizer instance
        batch_size: Batch size
        seq_length: Độ dài sequence (số tokens)
        device: Device
    """
    # Lấy vocab size
    if hasattr(tokenizer, 'vocab_size'):
        vocab_size = tokenizer.vocab_size
    elif hasattr(tokenizer, 'get_vocab'):
        vocab_size = len(tokenizer.get_vocab())
    else:
        vocab_size = 32000  # Default fallback
    
    # Tạo input_ids với random tokens (tránh special tokens)
    # Bắt đầu từ token 10 để tránh các special tokens ở đầu vocab
    input_ids = torch.randint(10, vocab_size - 1, (batch_size, seq_length), device=device)
    
    # Tạo attention_mask (tất cả = 1 vì không có padding)
    attention_mask = torch.ones((batch_size, seq_length), device=device, dtype=torch.long)
    
    # Tạo labels (giống input_ids nhưng có một số tokens được mask)
    # Giả sử prompt_len = seq_length // 4, phần còn lại là target
    prompt_len = seq_length // 4
    labels = input_ids.clone()
    labels[:, :prompt_len] = -100  # Mask prompt part
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_mask,
        'labels': labels
    }


def test_forward_backward(model, batch, use_bf16=True):
    """
    Test forward và backward pass
    
    Args:
        model: Model instance
        batch: Batch dictionary
        use_bf16: Sử dụng bfloat16 hay không
    
    Returns:
        success: True nếu thành công, False nếu OOM
        error_msg: Error message nếu có
    """
    try:
        # Forward pass
        with torch.cuda.amp.autocast(enabled=use_bf16, dtype=torch.bfloat16 if use_bf16 else torch.float32):
            outputs = model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                labels=batch['labels']
            )
            
            loss = outputs.loss
        
        # Backward pass
        loss.backward()
        
        # Zero gradients (giống như training)
        model.zero_grad()
        
        return True, None
        
    except RuntimeError as e:
        if "out of memory" in str(e).lower() or "cuda" in str(e).lower():
            return False, str(e)
        else:
            raise e


def test_oom_limits(model, tokenizer, batch_size=128, start_length=256, max_length=4096, step=256):
    """
    Test các độ dài sequence khác nhau để tìm giới hạn OOM
    
    Args:
        model: Model instance
        tokenizer: Tokenizer instance
        batch_size: Batch size
        start_length: Độ dài bắt đầu test
        max_length: Độ dài tối đa để test
        step: Bước tăng độ dài
    
    Returns:
        results: Dictionary chứa kết quả test
    """
    results = {
        'batch_size': batch_size,
        'tests': [],
        'max_safe_length': None,
        'oom_length': None
    }
    
    print(f"\n{'='*80}")
    print(f"🧪 BẮT ĐẦU TEST OOM")
    print(f"{'='*80}")
    print(f"Batch size: {batch_size}")
    print(f"Start length: {start_length}")
    print(f"Max length: {max_length}")
    print(f"Step: {step}")
    print(f"{'='*80}\n")
    
    device = next(model.parameters()).device
    use_bf16 = next(model.parameters()).dtype == torch.bfloat16
    
    # Clear memory trước khi bắt đầu
    clear_gpu_memory()
    initial_memory = get_gpu_memory()
    if initial_memory:
        print(f"Initial GPU memory: {initial_memory['allocated']:.2f} GB allocated, {initial_memory['reserved']:.2f} GB reserved\n")
    
    seq_lengths = list(range(start_length, max_length + 1, step))
    
    for seq_length in seq_lengths:
        print(f"Testing sequence length: {seq_length} tokens...", end=" ", flush=True)
        
        # Clear memory trước mỗi test
        clear_gpu_memory()
        
        try:
            # Tạo batch
            batch = create_fake_batch(tokenizer, batch_size=batch_size, seq_length=seq_length, device=device)
            
            # Get memory before forward
            mem_before = get_gpu_memory()
            
            # Test forward + backward
            success, error_msg = test_forward_backward(model, batch, use_bf16=use_bf16)
            
            # Get memory after
            mem_after = get_gpu_memory()
            
            if success:
                print(f"✅ OK")
                if mem_before and mem_after:
                    mem_used = mem_after['allocated'] - mem_before['allocated']
                    print(f"   Memory used: {mem_used:.2f} GB")
                
                results['tests'].append({
                    'seq_length': seq_length,
                    'success': True,
                    'memory_before': mem_before,
                    'memory_after': mem_after,
                })
                results['max_safe_length'] = seq_length
                
            else:
                print(f"❌ OOM: {error_msg}")
                results['tests'].append({
                    'seq_length': seq_length,
                    'success': False,
                    'error': error_msg,
                    'memory_before': mem_before,
                })
                results['oom_length'] = seq_length
                break
                
        except Exception as e:
            print(f"❌ ERROR: {str(e)}")
            results['tests'].append({
                'seq_length': seq_length,
                'success': False,
                'error': str(e),
            })
            results['oom_length'] = seq_length
            break
        
        # Clear memory sau mỗi test
        clear_gpu_memory()
    
    return results


def print_results(results):
    """In kết quả test"""
    print(f"\n{'='*80}")
    print(f"📊 KẾT QUẢ TEST")
    print(f"{'='*80}")
    
    print(f"\nBatch size: {results['batch_size']}")
    
    if results['max_safe_length']:
        print(f"✅ Max safe sequence length: {results['max_safe_length']} tokens")
    
    if results['oom_length']:
        print(f"❌ OOM at sequence length: {results['oom_length']} tokens")
    
    print(f"\nChi tiết các test:")
    print(f"{'Seq Length':<15} {'Status':<10} {'Memory Before':<20} {'Memory After':<20}")
    print("-" * 80)
    
    for test in results['tests']:
        seq_len = test['seq_length']
        status = "✅ OK" if test['success'] else "❌ FAIL"
        mem_before = f"{test['memory_before']['allocated']:.2f} GB" if test.get('memory_before') else "N/A"
        mem_after = f"{test['memory_after']['allocated']:.2f} GB" if test.get('memory_after') else "N/A"
        
        print(f"{seq_len:<15} {status:<10} {mem_before:<20} {mem_after:<20}")
        
        if not test['success'] and 'error' in test:
            print(f"   Error: {test['error']}")


def main():
    import argparse
    
    parser = argparse.ArgumentParser(description="Test OOM limits với batch size 128")
    parser.add_argument("--config", type=str, default="config.json", help="Path to config file")
    parser.add_argument("--batch-size", type=int, default=128, help="Batch size to test")
    parser.add_argument("--start-length", type=int, default=256, help="Starting sequence length")
    parser.add_argument("--max-length", type=int, default=4096, help="Maximum sequence length to test")
    parser.add_argument("--step", type=int, default=256, help="Step size for increasing sequence length")
    parser.add_argument("--output", type=str, default=None, help="Output file to save results (JSON)")
    
    args = parser.parse_args()
    
    if not torch.cuda.is_available():
        print("❌ CUDA không khả dụng! Script này cần GPU.")
        return
    
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
    
    # Load model
    model, tokenizer = load_model_and_tokenizer(args.config)
    
    # Test OOM limits
    results = test_oom_limits(
        model, 
        tokenizer, 
        batch_size=args.batch_size,
        start_length=args.start_length,
        max_length=args.max_length,
        step=args.step
    )
    
    # Print results
    print_results(results)
    
    # Save results if output file specified
    if args.output:
        # Convert to JSON-serializable format
        json_results = {
            'batch_size': results['batch_size'],
            'max_safe_length': results['max_safe_length'],
            'oom_length': results['oom_length'],
            'tests': []
        }
        
        for test in results['tests']:
            json_test = {
                'seq_length': test['seq_length'],
                'success': test['success'],
            }
            if 'error' in test:
                json_test['error'] = test['error']
            if test.get('memory_before'):
                json_test['memory_before_gb'] = test['memory_before']['allocated']
            if test.get('memory_after'):
                json_test['memory_after_gb'] = test['memory_after']['allocated']
            
            json_results['tests'].append(json_test)
        
        with open(args.output, 'w', encoding='utf-8') as f:
            json.dump(json_results, f, indent=2)
        print(f"\n💾 Results saved to {args.output}")
    
    print("\n✅ Test hoàn tất!")


if __name__ == "__main__":
    main()

