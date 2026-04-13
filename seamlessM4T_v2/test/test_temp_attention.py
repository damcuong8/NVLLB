"""
Test script to directly test SeamlessM4Tv2Attention from temp.py (lines 861-970)
and compare with reference implementation
"""

import torch
import torch.nn as nn
import sys
import os
import re
from typing import Optional

# Read and extract the SeamlessM4Tv2Attention class from temp.py
def extract_attention_class():
    """Extract SeamlessM4Tv2Attention class from temp.py"""
    temp_file = os.path.join(os.path.dirname(__file__), "temp.py")
    
    with open(temp_file, 'r', encoding='utf-8') as f:
        content = f.read()
    
    # Find the class definition (lines 861-970)
    lines = content.split('\n')
    class_start = None
    class_end = None
    
    for i, line in enumerate(lines, 1):
        if i == 861 and 'class SeamlessM4Tv2Attention' in line:
            class_start = i - 1  # 0-indexed
        if i == 970 and class_start is not None:
            class_end = i
            break
    
    if class_start is None or class_end is None:
        raise ValueError("Could not find SeamlessM4Tv2Attention class in temp.py")
    
    # Extract the class code
    class_code = '\n'.join(lines[class_start:class_end])
    
    # Create a minimal namespace with required imports
    namespace = {
        'torch': torch,
        'nn': nn,
        'Optional': Optional,
        'logger': type('Logger', (), {'warning_once': lambda self, msg: None})(),
    }
    
    # Try to add minimal mock for deprecate_kwarg
    def deprecate_kwarg(old_name, new_name, version):
        def decorator(func):
            return func
        return decorator
    
    namespace['deprecate_kwarg'] = deprecate_kwarg
    
    # Try to add minimal mock for Cache types
    class MockCache:
        pass
    
    namespace['Cache'] = MockCache
    namespace['EncoderDecoderCache'] = MockCache
    
    # Execute the class definition
    try:
        exec(class_code, namespace)
        return namespace['SeamlessM4Tv2Attention']
    except Exception as e:
        print(f"Error extracting class: {e}")
        print("Will use manual implementation instead")
        return None


class ReferenceAttention(nn.Module):
    """Reference implementation using scaled_dot_product_attention"""
    def __init__(
        self,
        embed_dim: int,
        num_heads: int,
        dropout: float = 0.0,
        is_decoder: bool = False,
        bias: bool = True,
        is_causal: bool = False,
        layer_idx: Optional[int] = None,
    ):
        super().__init__()
        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.dropout = dropout
        self.head_dim = embed_dim // num_heads
        self.scaling = self.head_dim**-0.5
        self.is_decoder = is_decoder
        self.is_causal = is_causal
        self.layer_idx = layer_idx
        
        self.k_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.v_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.q_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
        self.out_proj = nn.Linear(embed_dim, embed_dim, bias=bias)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        encoder_hidden_states: Optional[torch.Tensor] = None,
        past_key_values: Optional = None,
        attention_mask: Optional[torch.Tensor] = None,
        output_attentions: bool = False,
        cache_position: Optional[torch.Tensor] = None,
    ):
        """Reference implementation using scaled_dot_product_attention"""
        is_cross_attention = encoder_hidden_states is not None
        batch_size, seq_length = hidden_states.shape[:2]
        
        current_states = encoder_hidden_states if is_cross_attention else hidden_states
        
        key_states = self.k_proj(current_states)
        value_states = self.v_proj(current_states)
        key_states = key_states.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        query_states = self.q_proj(hidden_states)
        query_states = query_states.reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        
        dropout_p = self.dropout if self.training else 0.0
        
        context_states = torch.nn.functional.scaled_dot_product_attention(
            query_states,
            key_states,
            value_states,
            attn_mask=attention_mask,
            dropout_p=dropout_p,
            is_causal=self.is_causal,
            scale=self.scaling,
        )
        
        context_states = context_states.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_length, -1)
        attn_output = self.out_proj(context_states)
        
        attn_weights = None
        return attn_output, attn_weights


def create_test_inputs(batch_size=2, seq_length=10, embed_dim=512, is_cross_attention=False):
    """Create test input tensors"""
    hidden_states = torch.randn(batch_size, seq_length, embed_dim)
    if is_cross_attention:
        encoder_hidden_states = torch.randn(batch_size, seq_length + 2, embed_dim)
        key_length = seq_length + 2
    else:
        encoder_hidden_states = None
        key_length = seq_length
    
    # Create attention mask
    attention_mask = torch.ones(batch_size, key_length)
    attention_mask[0, -2:] = 0
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)
    attention_mask = (1.0 - attention_mask) * -10000.0
    
    return hidden_states, encoder_hidden_states, attention_mask


def compare_outputs(output1, output2, name1="Output 1", name2="Output 2", rtol=1e-4, atol=1e-5):
    """Compare two outputs"""
    attn_output1, attn_weights1 = output1
    attn_output2, attn_weights2 = output2
    
    print(f"\n{'='*80}")
    print(f"Comparing {name1} vs {name2}")
    print(f"{'='*80}")
    
    print(f"\nAttention Output:")
    print(f"  Shape: {name1}={attn_output1.shape}, {name2}={attn_output2.shape}")
    if attn_output1.shape == attn_output2.shape:
        max_diff = torch.abs(attn_output1 - attn_output2).max().item()
        mean_diff = torch.abs(attn_output1 - attn_output2).mean().item()
        is_close = torch.allclose(attn_output1, attn_output2, rtol=rtol, atol=atol)
        print(f"  Max difference: {max_diff:.6e}")
        print(f"  Mean difference: {mean_diff:.6e}")
        print(f"  All close (rtol={rtol}, atol={atol}): {is_close}")
    else:
        print(f"  ❌ Shape mismatch!")
    
    print(f"\nAttention Weights:")
    if attn_weights1 is not None and attn_weights2 is not None:
        print(f"  Shape: {name1}={attn_weights1.shape}, {name2}={attn_weights2.shape}")
        if attn_weights1.shape == attn_weights2.shape:
            max_diff = torch.abs(attn_weights1 - attn_weights2).max().item()
            mean_diff = torch.abs(attn_weights1 - attn_weights2).mean().item()
            is_close = torch.allclose(attn_weights1, attn_weights2, rtol=rtol, atol=atol)
            print(f"  Max difference: {max_diff:.6e}")
            print(f"  Mean difference: {mean_diff:.6e}")
            print(f"  All close (rtol={rtol}, atol={atol}): {is_close}")
    elif attn_weights1 is None and attn_weights2 is None:
        print(f"  Both are None")
    else:
        print(f"  ⚠️  One is None: {name1}={attn_weights1 is None}, {name2}={attn_weights2 is None}")


def main():
    """Run comparison test"""
    print("\n" + "="*80)
    print("Testing SeamlessM4Tv2Attention from temp.py (lines 861-970)")
    print("="*80)
    
    # Try to extract the class from temp.py
    TempAttention = extract_attention_class()
    
    if TempAttention is None:
        print("\n⚠️  Could not extract class from temp.py")
        print("Please run test_attention_comparison.py instead for manual implementation test")
        return
    
    print("\n✓ Successfully extracted SeamlessM4Tv2Attention from temp.py")
    
    # Set random seed
    torch.manual_seed(42)
    
    embed_dim = 512
    num_heads = 8
    batch_size = 2
    seq_length = 10
    
    # Create modules with same weights
    temp_attn = TempAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.1,
        is_decoder=False,
        bias=True,
        is_causal=False,
        config=None,
        layer_idx=None,
    )
    
    ref_attn = ReferenceAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.1,
        is_decoder=False,
    )
    
    # Copy weights
    ref_attn.load_state_dict(temp_attn.state_dict())
    
    # Test self-attention
    print("\n" + "="*80)
    print("TEST: Self-Attention")
    print("="*80)
    
    hidden_states, _, attention_mask = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim, is_cross_attention=False
    )
    
    temp_attn.eval()
    ref_attn.eval()
    
    with torch.no_grad():
        temp_output = temp_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        
        ref_output = ref_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
    
    compare_outputs(temp_output, ref_output, "temp.py", "Reference (scaled_dot_product_attention)")
    
    # Test cross-attention
    print("\n" + "="*80)
    print("TEST: Cross-Attention")
    print("="*80)
    
    temp_attn_cross = TempAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.1,
        is_decoder=True,
        bias=True,
        is_causal=False,
        config=None,
        layer_idx=0,
    )
    
    ref_attn_cross = ReferenceAttention(
        embed_dim=embed_dim,
        num_heads=num_heads,
        dropout=0.1,
        is_decoder=True,
        layer_idx=0,
    )
    
    ref_attn_cross.load_state_dict(temp_attn_cross.state_dict())
    
    hidden_states, encoder_hidden_states, attention_mask = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim, is_cross_attention=True
    )
    
    temp_attn_cross.eval()
    ref_attn_cross.eval()
    
    with torch.no_grad():
        temp_output = temp_attn_cross(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        
        ref_output = ref_attn_cross(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
    
    compare_outputs(temp_output, ref_output, "temp.py", "Reference (scaled_dot_product_attention)")
    
    print("\n" + "="*80)
    print("All tests completed!")
    print("="*80)


if __name__ == "__main__":
    main()

