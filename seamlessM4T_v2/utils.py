import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Tuple, Optional



def compute_token_kd_loss(
    text_pivot_logits: torch.Tensor,
    audio_logits: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 2.0,
    ignore_index: int = -100,
    reduction: str = "mean",
) -> Tuple[torch.Tensor, int]:
    """
    Compute token-level Knowledge Distillation (KL) loss between teacher logits
    (text_pivot_logits) and student logits (text_logits), aligned by labels.
    
    Args:
        text_pivot_logits: Teacher logits, shape (B, L, V).
        audio_logits: Student logits, shape (B, L, V).
        labels: Target token ids, shape (B, L). Positions with value == ignore_index are masked out.
        tau: Temperature for softening distributions.
        ignore_index: Value in labels used to ignore positions (commonly -100).
        reduction: "mean" or "sum". "mean" divides by number of valid tokens.
    
    Returns:
        kd_loss: scalar tensor (the KL loss, scaled by tau^2).
        n_valid_tokens: int, number of tokens used in the loss (for logging).
    """
    # Basic checks
    assert text_pivot_logits.dim() == 3 and audio_logits.dim() == 3, "Logits must be (B,L,V)"
    assert text_pivot_logits.shape == audio_logits.shape, "Teacher and student logits must have same shape"
    assert labels.dim() == 2, "Labels must be (B, L)"
    B, L, V = audio_logits.shape

    # Create mask of valid positions (1 for valid tokens, 0 for ignored)
    device = labels.device
    mask = (labels != ignore_index).to(dtype=audio_logits.dtype, device=device)  # (B, L)
    # Keep as tensor to avoid graph breaks under torch.compile
    n_valid_tokens_t = mask.sum()  # 0-dim tensor

    # Compute softened distributions
    T = float(tau)
    # student: log-probs
    student_log_prob = F.log_softmax(audio_logits / T, dim=-1)  # (B, L, V)
    # teacher: probs (detach so teacher not in grad graph)
    with torch.no_grad():
        teacher_prob = F.log_softmax(text_pivot_logits / T, dim=-1)       # (B, L, V)

    # KL per token: F.kl_div expects input=log_prob (student) and target=prob (teacher)
    # Use reduction='none' to keep per-element values, then sum over vocab to get per-token KL
    kl_per_elem = F.kl_div(student_log_prob, teacher_prob, reduction="none", log_target=True)  # (B, L, V)
    kl_per_token = kl_per_elem.sum(dim=-1)  # (B, L)

    # apply mask: zero out ignored positions
    kl_per_token = kl_per_token * mask  # (B, L)

    # sum and scale by T^2 (Hinton et al.)
    kl_sum = kl_per_token.sum()  # scalar

    kd_loss = kl_sum * (T * T)

    if reduction == "mean":
        # Safe divide without Python int conversion; clamp to avoid div-by-zero
        kd_loss = kd_loss / n_valid_tokens_t.clamp_min(1)
    elif reduction == "sum":
        # already sum; keep as is
        pass
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    # Return tensor for n_valid_tokens to preserve compile graph; callers can .item() for logging outside compiled regions
    return kd_loss, n_valid_tokens_t


def compute_encoder_kd_loss(
    teacher_hidden_states: torch.Tensor,
    student_hidden_states: torch.Tensor,
    labels_attention_mask: Optional[torch.Tensor] = None,
    audio_attention_mask: Optional[torch.Tensor] = None,
    reduction: str = "mean",
) -> torch.Tensor:
    """
    Compute MSE loss between mean-pooled encoder hidden states for knowledge distillation.
    
    Args:
        teacher_hidden_states: Teacher encoder hidden states, shape (B, L, H).
        student_hidden_states: Student encoder hidden states, shape (B, L, H).
        attention_mask: Attention mask, shape (B, L). 1 for valid tokens, 0 for padding.
                       If None, no masking is applied.
        reduction: "mean" or "sum". "mean" averages over batch size.
    
    Returns:
        mse_loss: scalar tensor (MSE loss between mean-pooled representations).
    """
    # Basic checks
    assert teacher_hidden_states.dim() == 3 and student_hidden_states.dim() == 3, "Hidden states must be (B, L, H)"
    assert teacher_hidden_states.shape[0] == student_hidden_states.shape[0], "Batch size must match"
    B = teacher_hidden_states.shape[0]
    
    device = teacher_hidden_states.device
    dtype = teacher_hidden_states.dtype
    
    # Mean pooling với attention mask
    if labels_attention_mask is not None and audio_attention_mask is not None:
        # labels_attention_mask shape: (B, L), chuyển thành (B, L, 1) để broadcast
        labels_attention_mask = labels_attention_mask.to(dtype=dtype, device=device).unsqueeze(-1)  # (B, L, 1)
        audio_attention_mask = audio_attention_mask.to(dtype=dtype, device=device).unsqueeze(-1)  # (B, L, 1)
        # Mean pooling với attention mask
        teacher_pooled = (teacher_hidden_states * labels_attention_mask).mean(dim=1)  # (B, H)
        student_pooled = (student_hidden_states * audio_attention_mask).mean(dim=1)  # (B, H)
    else:
        # Không có mask, mean pooling đơn giản
        teacher_pooled = teacher_hidden_states.mean(dim=1)  # (B, H)
        student_pooled = student_hidden_states.mean(dim=1)  # (B, H)
    
    # Tính MSE loss
    mse_per_sample = F.mse_loss(teacher_pooled, student_pooled, reduction="none")  # (B, H)
    mse_per_sample = mse_per_sample.mean(dim=-1)  # (B,) - mean over hidden dimension test sum loss too large
    
    if reduction == "mean":
        mse_loss = mse_per_sample.mean()  # scalar
    elif reduction == "sum":
        mse_loss = mse_per_sample.sum()  # scalar
    else:
        raise ValueError(f"Unknown reduction: {reduction}")
    
    return mse_loss