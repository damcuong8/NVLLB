import torch
import torch.nn as nn
import torch.nn.functional as F
from collections import OrderedDict
from typing import Tuple, Optional, Dict, Any, Union



def compute_token_kd_loss(
    text_pivot_logits: torch.Tensor,
    audio_logits: torch.Tensor,
    labels: torch.Tensor,
    tau_dkd: float = 2.0,
    tau_dtkd: float = 2.0,
    alpha: float = 1.0,
    beta: float = 1.0,
    beta_adaptive: bool = False,
    beta_min: float = 1.0,
    beta_max: float = 8.0,
    dtkd_weight: float = 0.0,
    ignore_index: int = -100,
    reduction: str = "mean",
    return_kd_stats: bool = False,
) -> Tuple[torch.Tensor, int, Dict[str, float]]:
    """
    Compute token-level Decoupled Knowledge Distillation (DKD) loss.

    DKD splits KD into:
      - TCKD: target-class KD
      - NCKD: non-target-class KD
    Final per-token loss:
      alpha * TCKD + beta_eff * NCKD

    If beta_adaptive is True, beta_eff is computed per batch from teacher margins:
      m_i = p_t^{(i)}(top-1) - p_t^{(i)}(top-2)  (per valid token, over vocab V)
      m_bar = mean_i(m_i)
      beta_eff = beta_min + (1 - m_bar) * (beta_max - beta_min)

    Reference:
        Decoupled Knowledge Distillation (DKD): https://arxiv.org/pdf/2404.12711

    Note:
        Modified for this codebase: LM logits (B, L, V), ``ignore_index`` masking,
        classic KD ``tau_dkd**2`` scaling, optional ``beta_adaptive``, and an optional
        extra DTKD term via ``dtkd_weight``. Not a line-by-line reproduction of the paper.

    Args:
        text_pivot_logits: Teacher logits, shape (B, L, V).
        audio_logits: Student logits, shape (B, L, V).
        labels: Target token ids, shape (B, L). Positions with value == ignore_index are masked out.
        tau_dkd: Temperature for DKD soft targets (TCKD/NCKD) and ``tau_dkd**2`` scaling.
        tau_dtkd: Base temperature ``T`` inside ``compute_DTKD_loss`` (scales dynamic ``T_stu``, ``T_tea``).
        beta_adaptive: If True, replace fixed beta with schedule from m_bar (requires V >= 2).
        beta_min, beta_max: Range for adaptive beta (ignored if beta_adaptive is False).
        dtkd_weight: Weight for extra Dynamic-Temperature KD (0 disables).
        ignore_index: Value in labels used to ignore positions (commonly -100).
        reduction: "mean" or "sum". "mean" divides by number of valid tokens.
    
    Returns:
        (kd_loss, n_valid_tokens, kd_stats) where ``kd_stats`` is an empty dict
        when ``return_kd_stats`` is False.
    """
    assert text_pivot_logits.dim() == 3 and audio_logits.dim() == 3, "Logits must be (B,L,V)"
    assert text_pivot_logits.shape == audio_logits.shape, "Teacher and student logits must have same shape"
    assert labels.dim() == 2, "Labels must be (B, L)"
    _, _, V = audio_logits.shape

    valid_mask = labels != ignore_index  # (B, L)
    n_valid_tokens_t = valid_mask.sum()
    if n_valid_tokens_t.item() == 0:
        kd_stats: Dict[str, float] = {}
        if return_kd_stats:
            kd_stats = {
                "kd/n_valid_tokens": 0.0,
                "kd/beta_eff": float(beta),
                "kd/m_bar": 0.0,
            }
        return (
            torch.zeros((), device=audio_logits.device, dtype=audio_logits.dtype),
            n_valid_tokens_t,
            kd_stats,
        )

    T_dkd = float(tau_dkd)
    student_log_prob = F.log_softmax(audio_logits / T_dkd, dim=-1)  # (B, L, V)
    with torch.no_grad():
        teacher_prob = F.softmax(text_pivot_logits / T_dkd, dim=-1)  # (B, L, V)

    # Flatten valid tokens only: (N, V), labels: (N,)
    s_log = student_log_prob[valid_mask]
    t_prob = teacher_prob[valid_mask]
    target = labels[valid_mask].long()
    target_idx = target.unsqueeze(1)  # (N, 1)
    eps = 1e-8

    # ----- TCKD -----
    s_t_log = s_log.gather(dim=1, index=target_idx)  # log p_s(y), (N,1)
    t_t = t_prob.gather(dim=1, index=target_idx)  # p_t(y), (N,1)
    s_t = s_t_log.exp()
    s_nt = (1.0 - s_t).clamp_min(eps)
    t_nt = (1.0 - t_t).clamp_min(eps)
    s_nt_log = torch.log(s_nt)
    t_t_log = torch.log(t_t.clamp_min(eps))
    t_nt_log = torch.log(t_nt)
    tckd_per_token = (t_t * (t_t_log - s_t_log) + t_nt * (t_nt_log - s_nt_log)).squeeze(1)  # (N,)

    # ----- NCKD -----
    non_target_mask = torch.ones_like(t_prob, dtype=torch.bool)
    non_target_mask.scatter_(1, target_idx, False)
    t_non = t_prob.masked_fill(~non_target_mask, 0.0)
    s_non = s_log.exp().masked_fill(~non_target_mask, 0.0)
    t_non = t_non / t_non.sum(dim=1, keepdim=True).clamp_min(eps)
    s_non = s_non / s_non.sum(dim=1, keepdim=True).clamp_min(eps)
    nckd_per_token = (t_non * (torch.log(t_non.clamp_min(eps)) - torch.log(s_non.clamp_min(eps)))).sum(dim=1)

    m_bar_value = 0.0
    if beta_adaptive and V >= 2:
        top2_vals, _ = t_prob.topk(k=2, dim=-1)
        m_per_token = top2_vals[:, 0] - top2_vals[:, 1]
        m_bar = m_per_token.mean().clamp(0.0, 1.0)
        m_bar_value = float(m_bar.detach().item())
        beta_eff = beta_min + (1.0 - m_bar) * (beta_max - beta_min)
    else:
        beta_eff = beta
        if V >= 2:
            top2_vals, _ = t_prob.topk(k=2, dim=-1)
            m_per_token = top2_vals[:, 0] - top2_vals[:, 1]
            m_bar_value = float(m_per_token.mean().clamp(0.0, 1.0).detach().item())

    dkd_per_token = (alpha * tckd_per_token + beta_eff * nckd_per_token) * (T_dkd * T_dkd)

    if reduction == "mean":
        kd_loss = dkd_per_token.mean()
    elif reduction == "sum":
        kd_loss = dkd_per_token.sum()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    dtkd_stats: Optional[Dict[str, float]] = None
    if dtkd_weight != 0.0:
        dtkd_result = compute_DTKD_loss(
            text_pivot_logits,
            audio_logits,
            labels,
            tau=tau_dtkd,
            ignore_index=ignore_index,
            reduction=reduction,
            return_temperature_stats=return_kd_stats,
        )
        if return_kd_stats:
            dtkd_loss, _, dtkd_stats = dtkd_result
        else:
            dtkd_loss, _ = dtkd_result
        kd_loss = kd_loss + dtkd_weight * dtkd_loss

    kd_stats: Dict[str, float] = {}
    if return_kd_stats:
        kd_stats = {
            "kd/n_valid_tokens": float(n_valid_tokens_t.detach().item()),
            "kd/tau_dkd": float(T_dkd),
            "kd/alpha": float(alpha),
            "kd/beta_eff": float(beta_eff.detach().item()) if isinstance(beta_eff, torch.Tensor) else float(beta_eff),
            "kd/m_bar": m_bar_value,
            "kd/dtkd_weight": float(dtkd_weight),
        }
        if dtkd_stats is not None:
            kd_stats.update(dtkd_stats)
    return kd_loss, n_valid_tokens_t, kd_stats


def compute_DTKD_loss(
    text_pivot_logits: torch.Tensor,
    audio_logits: torch.Tensor,
    labels: torch.Tensor,
    tau: float = 2.0,
    ignore_index: int = -100,
    reduction: str = "mean",
    return_temperature_stats: bool = False,
) -> Union[Tuple[torch.Tensor, int], Tuple[torch.Tensor, int, Dict[str, float]]]:
    """
    Compute Dynamic Temperature Knowledge Distillation (DTKD) loss.

    For each sample in batch, compute one dynamic temperature from the sample's
    max logit, then apply KL(student || teacher) with DTKD scaling:
        dtkd = KL * T_tea * T_stu

    Reference:
        Decoupled / dynamic-temperature formulation: https://arxiv.org/pdf/2203.08679

    Note:
        Modified: per-sequence temperature from mean of per-token max logits over
        valid positions, ``ignore_index`` masking, and (B, L, V) layout. May differ
        from the original paper in pooling or temperature details.

    """
    assert text_pivot_logits.dim() == 3 and audio_logits.dim() == 3, "Logits must be (B,L,V)"
    assert text_pivot_logits.shape == audio_logits.shape, "Teacher and student logits must have same shape"
    assert labels.dim() == 2, "Labels must be (B, L)"

    valid_mask = labels != ignore_index  # (B, L)
    n_valid_tokens_t = valid_mask.sum()  # 0-dim tensor
    if n_valid_tokens_t.item() == 0:
        if return_temperature_stats:
            return (
                torch.zeros((), device=audio_logits.device, dtype=audio_logits.dtype),
                n_valid_tokens_t,
                {
                    "kd/tau_dtkd_base": float(tau),
                    "kd/t_stu_mean": 0.0,
                    "kd/t_stu_min": 0.0,
                    "kd/t_stu_max": 0.0,
                    "kd/t_tea_mean": 0.0,
                    "kd/t_tea_min": 0.0,
                    "kd/t_tea_max": 0.0,
                },
            )
        return torch.zeros((), device=audio_logits.device, dtype=audio_logits.dtype), n_valid_tokens_t

    T = float(tau)
    # One temperature per sample from mean(max-token-logits).
    # max over vocab per token -> mean over valid tokens per sample.
    valid_mask_f = valid_mask.to(dtype=audio_logits.dtype)
    n_valid_per_sample = valid_mask_f.sum(dim=1, keepdim=True).clamp_min(1.0)  # (B, 1)
    stu_token_max = audio_logits.amax(dim=-1)  # (B, L)
    tea_token_max = text_pivot_logits.amax(dim=-1)  # (B, L)
    l_stu_mx = ((stu_token_max * valid_mask_f).sum(dim=1, keepdim=True) / n_valid_per_sample).unsqueeze(-1)  # (B, 1, 1)
    l_tea_mx = ((tea_token_max * valid_mask_f).sum(dim=1, keepdim=True) / n_valid_per_sample).unsqueeze(-1)  # (B, 1, 1)
    denom = (l_tea_mx + l_stu_mx).clamp_min(1e-8)
    T_stu = 2.0 * l_stu_mx / denom * T
    T_tea = 2.0 * l_tea_mx / denom * T

    student_log_prob = F.log_softmax(audio_logits / T_stu, dim=-1)  # (B, L, V)
    with torch.no_grad():
        teacher_prob = F.softmax(text_pivot_logits / T_tea, dim=-1)  # (B, L, V)

    kl_per_token = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(dim=-1)  # (B, L)
    scale_per_sample = T_tea.squeeze(-1).squeeze(-1) * T_stu.squeeze(-1).squeeze(-1)  # (B,)
    dtkd_per_token = kl_per_token * scale_per_sample.unsqueeze(-1)  # (B, L)
    dtkd_per_token = dtkd_per_token * valid_mask.to(dtype=audio_logits.dtype)

    if reduction == "mean":
        dtkd_loss = dtkd_per_token.sum() / n_valid_tokens_t.clamp_min(1)
    elif reduction == "sum":
        dtkd_loss = dtkd_per_token.sum()
    else:
        raise ValueError(f"Unknown reduction: {reduction}")

    if return_temperature_stats:
        t_stu_flat = T_stu.squeeze(-1).squeeze(-1).detach()
        t_tea_flat = T_tea.squeeze(-1).squeeze(-1).detach()
        dtkd_stats: Dict[str, float] = {
            "kd/tau_dtkd_base": float(T),
            "kd/t_stu_mean": float(t_stu_flat.mean().item()),
            "kd/t_stu_min": float(t_stu_flat.min().item()),
            "kd/t_stu_max": float(t_stu_flat.max().item()),
            "kd/t_tea_mean": float(t_tea_flat.mean().item()),
            "kd/t_tea_min": float(t_tea_flat.min().item()),
            "kd/t_tea_max": float(t_tea_flat.max().item()),
        }
        return dtkd_loss, n_valid_tokens_t, dtkd_stats

    return dtkd_loss, n_valid_tokens_t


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