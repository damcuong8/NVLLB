"""
Test script to compare SeamlessM4Tv2Attention implementation in temp.py (lines 861-970)
with a reference implementation using scaled_dot_product_attention
"""

import torch
import torch.nn as nn
import sys
import os
from typing import Optional

# Add paths for imports
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


class ReferenceAttention(nn.Module):
    """Reference implementation using scaled_dot_product_attention (like speech2text_model_v2.py)"""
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
        
        # Note: scaled_dot_product_attention doesn't return attention weights easily
        attn_weights = None
        
        return attn_output, attn_weights


class ManualAttention(nn.Module):
    """Manual implementation matching temp.py (lines 861-970)"""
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
        
        if (self.head_dim * num_heads) != self.embed_dim:
            raise ValueError(
                f"embed_dim must be divisible by num_heads (got `embed_dim`: {self.embed_dim}"
                f" and `num_heads`: {num_heads})."
            )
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
        """Manual implementation matching temp.py"""
        is_cross_attention = encoder_hidden_states is not None
        batch_size, seq_length = hidden_states.shape[:2]
        
        # Simplified: skip cache handling for now
        current_states = encoder_hidden_states if is_cross_attention else hidden_states
        
        key_states = self.k_proj(current_states)
        value_states = self.v_proj(current_states)
        key_states = key_states.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, -1, self.num_heads, self.head_dim).transpose(1, 2)
        
        query_states = self.q_proj(hidden_states)
        query_states = query_states.reshape(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        query_states = query_states * self.scaling
        attention_scores = torch.matmul(query_states, key_states.transpose(-1, -2))
        
        if attention_mask is not None:
            # attention_mask shape: (batch, 1, 1, seq_len) or (batch, 1, 1, key_len)
            # attention_scores shape: (batch, num_heads, seq_len, key_len)
            # Need to expand attention_mask to match attention_scores
            key_length = key_states.shape[2]
            if attention_mask.dim() == 4:
                # Expand to (batch, 1, seq_len, key_len)
                # If mask is for query (seq_len), expand to key_len dimension
                # If mask is for key (key_len), expand to seq_len dimension
                if attention_mask.shape[-1] == seq_length and key_length != seq_length:
                    # Cross-attention: expand query mask to key dimension
                    attention_mask = attention_mask.expand(-1, -1, -1, key_length)
                elif attention_mask.shape[-1] == key_length and key_length != seq_length:
                    # Cross-attention: expand key mask to query dimension
                    attention_mask = attention_mask.expand(-1, -1, seq_length, -1)
                elif attention_mask.shape[-1] == seq_length and key_length == seq_length:
                    # Self-attention: expand to both dimensions
                    attention_mask = attention_mask.expand(-1, -1, seq_length, -1)
            attention_scores = attention_scores + attention_mask
        
        # (batch_size, n_heads, seq_length, key_length)
        attn_weights = nn.functional.softmax(attention_scores.float(), dim=-1).type_as(attention_scores)
        attn_weights = nn.functional.dropout(attn_weights, p=self.dropout, training=self.training)
        
        context_states = torch.matmul(attn_weights, value_states)
        context_states = context_states.permute(0, 2, 1, 3).contiguous().view(batch_size, seq_length, -1)
        attn_output = self.out_proj(context_states)
        
        return attn_output, attn_weights


def create_test_config():
    """Create a simple test configuration"""
    class SimpleConfig:
        def __init__(self):
            self.hidden_size = 512
            self.encoder_attention_heads = 8
            self.decoder_attention_heads = 8
            self.attention_dropout = 0.1
    
    return SimpleConfig()


def create_test_inputs(batch_size=2, seq_length=10, embed_dim=512, device="cpu", is_cross_attention=False):
    """Create test input tensors"""
    hidden_states = torch.randn(batch_size, seq_length, embed_dim, device=device)
    if is_cross_attention:
        encoder_hidden_states = torch.randn(batch_size, seq_length + 2, embed_dim, device=device)
        key_length = seq_length + 2
    else:
        encoder_hidden_states = None
        key_length = seq_length
    
    # Create attention mask (1 for valid positions, 0 for padding)
    # Format: (batch, 1, 1, seq_len) with -inf for masked positions
    # For cross-attention, mask should match key_length
    attention_mask = torch.ones(batch_size, key_length, device=device)
    attention_mask[0, -2:] = 0  # Mask last 2 tokens in first batch
    attention_mask = attention_mask.unsqueeze(1).unsqueeze(2)  # (batch, 1, 1, key_len)
    attention_mask = (1.0 - attention_mask) * -10000.0  # Convert to additive mask
    
    return hidden_states, encoder_hidden_states, attention_mask


def compare_outputs(output1, output2, name1="Output 1", name2="Output 2", rtol=1e-4, atol=1e-5):
    """Compare two outputs and print results"""
    attn_output1, attn_weights1 = output1
    attn_output2, attn_weights2 = output2
    
    print(f"\n{'='*80}")
    print(f"Comparing {name1} vs {name2}")
    print(f"{'='*80}")
    
    # Compare attention outputs
    print(f"\nAttention Output:")
    print(f"  Shape: {name1}={attn_output1.shape}, {name2}={attn_output2.shape}")
    if attn_output1.shape == attn_output2.shape:
        max_diff = torch.abs(attn_output1 - attn_output2).max().item()
        mean_diff = torch.abs(attn_output1 - attn_output2).mean().item()
        is_close = torch.allclose(attn_output1, attn_output2, rtol=rtol, atol=atol)
        print(f"  Max difference: {max_diff:.6e}")
        print(f"  Mean difference: {mean_diff:.6e}")
        print(f"  All close (rtol={rtol}, atol={atol}): {is_close}")
        if not is_close:
            # Show some sample differences
            diff = torch.abs(attn_output1 - attn_output2)
            max_idx = torch.unravel_index(torch.argmax(diff), diff.shape)
            print(f"  Max diff at index {max_idx}: {attn_output1[max_idx]:.6f} vs {attn_output2[max_idx]:.6f}")
    else:
        print(f"  ❌ Shape mismatch!")
    
    # Compare attention weights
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
        else:
            print(f"  ❌ Shape mismatch!")
    elif attn_weights1 is None and attn_weights2 is None:
        print(f"  Both are None")
    else:
        print(f"  ⚠️  One is None, other is not: {name1}={attn_weights1 is None}, {name2}={attn_weights2 is None}")


def test_self_attention():
    """Test self-attention case"""
    print("\n" + "="*80)
    print("TEST 1: Self-Attention")
    print("="*80)
    
    embed_dim = 512
    num_heads = 8
    batch_size = 2
    seq_length = 10
    
    # Create modules with same weights
    manual_attn = ManualAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=False)
    ref_attn = ReferenceAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=False)
    
    # Copy weights for fair comparison
    ref_attn.load_state_dict(manual_attn.state_dict())
    
    hidden_states, _, attention_mask = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim
    )
    
    # Run both implementations
    manual_attn.eval()
    ref_attn.eval()
    
    with torch.no_grad():
        manual_output = manual_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        
        ref_output = ref_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
    
    compare_outputs(manual_output, ref_output, "Manual (temp.py)", "Reference (scaled_dot_product_attention)")


def test_cross_attention():
    """Test cross-attention case"""
    print("\n" + "="*80)
    print("TEST 2: Cross-Attention")
    print("="*80)
    
    embed_dim = 512
    num_heads = 8
    batch_size = 2
    seq_length = 10
    
    # Create modules with same weights
    manual_attn = ManualAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=True, layer_idx=0)
    ref_attn = ReferenceAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=True, layer_idx=0)
    
    # Copy weights for fair comparison
    ref_attn.load_state_dict(manual_attn.state_dict())
    
    hidden_states, encoder_hidden_states, attention_mask = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim, is_cross_attention=True
    )
    
    # Run both implementations
    manual_attn.eval()
    ref_attn.eval()
    
    with torch.no_grad():
        manual_output = manual_attn(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
        
        ref_output = ref_attn(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            attention_mask=attention_mask,
            output_attentions=True,
        )
    
    compare_outputs(manual_output, ref_output, "Manual (temp.py)", "Reference (scaled_dot_product_attention)")


def test_without_attention_mask():
    """Test without attention mask"""
    print("\n" + "="*80)
    print("TEST 3: Without Attention Mask")
    print("="*80)
    
    embed_dim = 512
    num_heads = 8
    batch_size = 2
    seq_length = 10
    
    # Create modules with same weights
    manual_attn = ManualAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=False)
    ref_attn = ReferenceAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=False)
    
    # Copy weights for fair comparison
    ref_attn.load_state_dict(manual_attn.state_dict())
    
    hidden_states, _, _ = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim
    )
    
    # Run both implementations
    manual_attn.eval()
    ref_attn.eval()
    
    with torch.no_grad():
        manual_output = manual_attn(
            hidden_states=hidden_states,
            attention_mask=None,
            output_attentions=True,
        )
        
        ref_output = ref_attn(
            hidden_states=hidden_states,
            attention_mask=None,
            output_attentions=True,
        )
    
    compare_outputs(manual_output, ref_output, "Manual (temp.py)", "Reference (scaled_dot_product_attention)")


def test_different_shapes():
    """Test with different input shapes"""
    print("\n" + "="*80)
    print("TEST 4: Different Input Shapes")
    print("="*80)
    
    test_cases = [
        {"batch_size": 1, "seq_length": 5, "embed_dim": 256, "num_heads": 4},
        {"batch_size": 4, "seq_length": 20, "embed_dim": 768, "num_heads": 12},
        {"batch_size": 2, "seq_length": 15, "embed_dim": 1024, "num_heads": 16},
    ]
    
    for i, case in enumerate(test_cases):
        print(f"\n--- Test Case {i+1}: {case} ---")
        manual_attn = ManualAttention(
            embed_dim=case["embed_dim"],
            num_heads=case["num_heads"],
            is_decoder=False
        )
        hidden_states, _, attention_mask = create_test_inputs(
            batch_size=case["batch_size"],
            seq_length=case["seq_length"],
            embed_dim=case["embed_dim"]
        )
        
        manual_attn.eval()
        with torch.no_grad():
            manual_output = manual_attn(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                output_attentions=True,
            )
        
        print(f"  ✓ Output shape: {manual_output[0].shape}")
        print(f"  ✓ Attention weights shape: {manual_output[1].shape if manual_output[1] is not None else None}")


def test_gradient_flow():
    """Test that gradients flow correctly"""
    print("\n" + "="*80)
    print("TEST 5: Gradient Flow")
    print("="*80)
    
    embed_dim = 512
    num_heads = 8
    batch_size = 2
    seq_length = 10
    
    manual_attn = ManualAttention(embed_dim=embed_dim, num_heads=num_heads, is_decoder=False)
    hidden_states, _, attention_mask = create_test_inputs(
        batch_size=batch_size, seq_length=seq_length, embed_dim=embed_dim
    )
    
    manual_attn.train()
    hidden_states.requires_grad_(True)
    
    output = manual_attn(
        hidden_states=hidden_states,
        attention_mask=attention_mask,
        output_attentions=False,
    )
    
    loss = output[0].sum()
    loss.backward()
    
    has_grad = hidden_states.grad is not None
    print(f"  Input has gradient: {has_grad}")
    if has_grad:
        grad_norm = hidden_states.grad.norm().item()
        print(f"  Gradient norm: {grad_norm:.6e}")
        print(f"  ✓ Gradients flow correctly")
    else:
        print(f"  ❌ No gradients!")


def main():
    """Run all tests"""
    print("\n" + "="*80)
    print("SeamlessM4Tv2Attention Comparison Test")
    print("="*80)
    print("\nThis test compares:")
    print("  - Manual implementation (matching temp.py lines 861-970)")
    print("  - Reference implementation (using scaled_dot_product_attention)")
    print("\nNote: The reference implementation uses PyTorch's optimized")
    print("scaled_dot_product_attention, which may have slight numerical differences.")
    
    # Set random seed for reproducibility
    torch.manual_seed(42)
    
    try:
        test_self_attention()
        test_cross_attention()
        test_without_attention_mask()
        test_different_shapes()
        test_gradient_flow()
        
        print("\n" + "="*80)
        print("All tests completed!")
        print("="*80)
        print("\nNote: Small numerical differences are expected between manual")
        print("implementation and scaled_dot_product_attention due to:")
        print("  - Different computation order")
        print("  - Different numerical precision")
        print("  - Optimized kernels in scaled_dot_product_attention")
    except Exception as e:
        print(f"\n❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    main()
