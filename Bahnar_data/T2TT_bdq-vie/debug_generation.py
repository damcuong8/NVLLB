"""
Script để debug vấn đề generation không dừng
"""
import torch
from unsloth import FastLanguageModel
from dataset import BidirectionalDataset

# Load model
print("Loading model...")
model, tokenizer = FastLanguageModel.from_pretrained(
    model_name="./vlsp_medical_mt",
    max_seq_length=256,
    dtype=torch.bfloat16,
)
FastLanguageModel.for_inference(model)

# Test prompt
test_text = "Research results showed that: The rate of 12-year-old children with fluor contaminated teeth including the suspicion level was 13.2%."

# Build prompt
dataset = BidirectionalDataset(
    vi_path="./vlsp-dataset-dedup/public_test.vi.txt",
    eng_path="./vlsp-dataset-dedup/public_test.en.txt",
    tokenizer=tokenizer,
    enable_thinking=False
)

prompt = dataset._build_prompt(test_text, "en2vi")
print("\n" + "="*70)
print("PROMPT:")
print("="*70)
print(prompt)
print("="*70)

# Tokenize
inputs = tokenizer(
    prompt,
    return_tensors="pt",
    truncation=True,
    max_length=256
).to(model.device)

print(f"\nPrompt length: {inputs['input_ids'].shape[1]} tokens")
print(f"EOS token ID: {tokenizer.eos_token_id}")
print(f"EOS token: {tokenizer.eos_token}")

# Generate với các settings khác nhau
print("\n" + "="*70)
print("GENERATION TEST")
print("="*70)

with torch.no_grad():
    outputs = model.generate(
        **inputs,
        max_new_tokens=256,
        temperature=0.3,
        top_p=0.85,
        top_k=10,
        repetition_penalty=1.3,
        do_sample=True,
        num_beams=1,
        pad_token_id=tokenizer.eos_token_id,
        eos_token_id=tokenizer.eos_token_id,
        return_dict_in_generate=True,
        output_scores=True,
    )

# Analyze output
output_ids = outputs.sequences[0].tolist()
prompt_len = inputs['input_ids'].shape[1]
generated_ids = output_ids[prompt_len:]

print(f"\nTotal output length: {len(output_ids)} tokens")
print(f"Generated length: {len(generated_ids)} tokens")
print(f"Max new tokens: 256")

# Check for EOS token
eos_id = tokenizer.eos_token_id
if eos_id in generated_ids:
    eos_idx = generated_ids.index(eos_id)
    print(f"\n✅ EOS token FOUND at position {eos_idx} in generated tokens")
    print(f"   Generated tokens before EOS: {eos_idx}")
    print(f"   Generated tokens after EOS: {len(generated_ids) - eos_idx - 1}")
else:
    print(f"\n❌ EOS token NOT FOUND in generated tokens!")
    print(f"   Model generated to max length without stopping")

# Check for thinking token
thinking_id = 151668  # </think>
if thinking_id in generated_ids:
    thinking_idx = generated_ids.index(thinking_id)
    print(f"\n✅ Thinking token FOUND at position {thinking_idx}")
else:
    print(f"\n❌ Thinking token NOT FOUND")

# Decode full output
full_text = tokenizer.decode(output_ids, skip_special_tokens=False)
print(f"\n" + "="*70)
print("FULL OUTPUT (with special tokens):")
print("="*70)
print(full_text)
print("="*70)

# Decode generated part only
generated_text = tokenizer.decode(generated_ids, skip_special_tokens=False)
print(f"\n" + "="*70)
print("GENERATED PART ONLY (with special tokens):")
print("="*70)
print(generated_text)
print("="*70)

# Check last few token probabilities if available
if hasattr(outputs, 'scores') and len(outputs.scores) > 0:
    print(f"\n" + "="*70)
    print("LAST 5 TOKEN PROBABILITIES:")
    print("="*70)
    last_scores = outputs.scores[-1][0]  # Last step, first batch
    probs = torch.softmax(last_scores, dim=-1)
    top_probs, top_indices = torch.topk(probs, 5)
    
    for prob, idx in zip(top_probs, top_indices):
        token = tokenizer.decode([idx.item()])
        is_eos = " (EOS)" if idx.item() == eos_id else ""
        print(f"  Token {idx.item():6d} ({token:20s}): {prob.item():.4f}{is_eos}")

# Check EOS probability at each step
if hasattr(outputs, 'scores'):
    print(f"\n" + "="*70)
    print("EOS TOKEN PROBABILITY OVER TIME:")
    print("="*70)
    eos_probs = []
    for i, score in enumerate(outputs.scores[:min(20, len(outputs.scores))]):  # First 20 steps
        probs = torch.softmax(score[0], dim=-1)
        eos_prob = probs[eos_id].item()
        eos_probs.append(eos_prob)
        token_id = generated_ids[i] if i < len(generated_ids) else None
        token = tokenizer.decode([token_id]) if token_id else "N/A"
        print(f"  Step {i:3d}: EOS prob = {eos_prob:.4f}, Generated token: {token_id} ({token})")
    
    if len(outputs.scores) > 20:
        # Check last 5 steps
        print(f"\n  ... (skipping middle steps) ...")
        for i in range(max(20, len(outputs.scores) - 5), len(outputs.scores)):
            probs = torch.softmax(outputs.scores[i][0], dim=-1)
            eos_prob = probs[eos_id].item()
            token_id = generated_ids[i] if i < len(generated_ids) else None
            token = tokenizer.decode([token_id]) if token_id else "N/A"
            print(f"  Step {i:3d}: EOS prob = {eos_prob:.4f}, Generated token: {token_id} ({token})")

print("\n" + "="*70)
print("ANALYSIS COMPLETE")
print("="*70)

