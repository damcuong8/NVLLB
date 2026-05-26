import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Tuple, Optional, Dict, Any, Union



def compute_token_kd_loss(
    text_pivot_logits: torch.Tensor,
    audio_logits: torch.Tensor,
    labels: torch.Tensor,
    temperature: float = 2.0,
    ignore_index: int = -100,
    reduction: str = "mean",
    return_kd_stats: bool = False,
) -> Tuple[torch.Tensor, int, Dict[str, float]]:
    """
    Compute token-level KD loss using PyTorch KLDiv (standard KD).

    This implementation applies:
      KL(softmax(teacher / T) || log_softmax(student / T)) * T^2
    over valid (non-ignored) tokens only.

    Args:
        text_pivot_logits: Teacher logits, shape (B, L, V).
        audio_logits: Student logits, shape (B, L, V).
        labels: Target token ids, shape (B, L). Positions with value == ignore_index are masked out.
        temperature: Temperature for soft targets and scaling.
        ignore_index: Value in labels used to ignore positions (commonly -100).
        reduction: "mean" or "sum". "mean" divides by number of valid tokens.
    
    Returns:
        (kd_loss, n_valid_tokens, kd_stats) where ``kd_stats`` is an empty dict
        when ``return_kd_stats`` is False.
    """
    assert text_pivot_logits.dim() == 3 and audio_logits.dim() == 3, "Logits must be (B,L,V)"
    assert text_pivot_logits.shape == audio_logits.shape, "Teacher and student logits must have same shape"
    assert labels.dim() == 2, "Labels must be (B, L)"

    valid_mask = labels != ignore_index  # (B, L)
    n_valid_tokens_t = valid_mask.sum()
    if n_valid_tokens_t.item() == 0:
        kd_stats: Dict[str, float] = {}
        if return_kd_stats:
            kd_stats = {
                "kd/n_valid_tokens": 0.0,
            }
        return (
            torch.zeros((), device=audio_logits.device, dtype=audio_logits.dtype),
            n_valid_tokens_t,
            kd_stats,
        )

    T = float(temperature)
    student_log_prob = F.log_softmax(audio_logits / T, dim=-1)  # (B, L, V)
    with torch.no_grad():
        teacher_prob = F.softmax(text_pivot_logits / T, dim=-1)  # (B, L, V)

    kl_per_token = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(dim=-1)  # (B, L)
    kd_per_token = kl_per_token * (T * T)
    kd_per_token = kd_per_token * valid_mask.to(dtype=audio_logits.dtype)

    if reduction == "mean":
        kd_loss = kd_per_token.sum() / n_valid_tokens_t.clamp_min(1)
    elif reduction == "sum":
        kd_loss = kd_per_token.sum()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    kd_stats: Dict[str, float] = {}
    if return_kd_stats:
        kd_stats = {
            "kd/n_valid_tokens": float(n_valid_tokens_t.detach().item()),
            "kd/temperature": float(T),
        }
    return kd_loss, n_valid_tokens_t, kd_stats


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