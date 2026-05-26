"""
Optimizer utilities for SeamlessM4T v2 training
Extracted from train_kaggle.py for better modularity
"""

import re
import logging
from typing import Optional, List, Tuple, Dict, Union

import torch
import torch.nn as nn

from configs import TrainingConfig


logger = logging.getLogger(__name__)


def _get_scope_weight_decay(config: TrainingConfig, scope: str) -> float:
    """Get weight decay value for a parameter scope."""
    if scope == "speech_encoder":
        return config.weight_decay_speech_encoder
    if scope == "text_decoder":
        return config.weight_decay_text_decoder
    raise ValueError(f"Unsupported scope for weight decay: {scope}")


# ---------------------------------------------------------------------------
# Optimizer (MuonAdamW, single GPU only)
# Adapted and modified from: https://github.com/karpathy/autoresearch/blob/master/train.py
# ---------------------------------------------------------------------------

polar_express_coeffs = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
]

# NOTE:
# Stage B/C progressively unfreezes decoder params, which introduces many more
# tensor shapes at optimizer step time. fullgraph=True + dynamic=False causes
# frequent recompiles and can hit Dynamo's recompile_limit.

@torch.compile(dynamic=True, fullgraph=False)
def adamw_step_fused(p, grad, exp_avg, exp_avg_sq, step_t, lr_t, beta1_t, beta2_t, eps_t, wd_t):
    exp_avg.lerp_(grad, 1 - beta1_t)
    exp_avg_sq.lerp_(grad.square(), 1 - beta2_t)
    bias1 = 1 - beta1_t ** step_t
    bias2 = 1 - beta2_t ** step_t
    denom = (exp_avg_sq / bias2).sqrt() + eps_t
    step_size = lr_t / bias1
    
    # Cautious weight decay
    mask = (exp_avg * p) >= 0
    p.mul_(1 - lr_t * wd_t * mask)
    
    p.add_(exp_avg / denom, alpha=-step_size)

@torch.compile(dynamic=True, fullgraph=False)
def muon_step_fused(stacked_grads, stacked_params, momentum_buffer, second_momentum_buffer,
                    momentum_t, lr_t, wd_t, beta2_t, ns_steps, red_dim):
    # Nesterov momentum
    momentum = momentum_t.to(stacked_grads.dtype)
    momentum_buffer.lerp_(stacked_grads, 1 - momentum)
    g = stacked_grads.lerp_(momentum_buffer, momentum)
    # Polar express orthogonalization
    X = g.bfloat16()
    X = X / (X.norm(dim=(-2, -1), keepdim=True) * 1.02 + 1e-6)
    if g.size(-2) > g.size(-1):
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X.mT @ X
            B = b * A + c * (A @ A)
            X = a * X + X @ B
    else:
        for a, b, c in polar_express_coeffs[:ns_steps]:
            A = X @ X.mT
            B = b * A + c * (A @ A)
            X = a * X + B @ X
    g = X
    # NorMuon variance reduction
    beta2 = beta2_t.to(g.dtype)
    v_mean = g.float().square().mean(dim=red_dim, keepdim=True)
    red_dim_size = g.size(red_dim)
    v_norm_sq = v_mean.sum(dim=(-2, -1), keepdim=True) * red_dim_size
    v_norm = v_norm_sq.sqrt()
    second_momentum_buffer.lerp_(v_mean.to(dtype=second_momentum_buffer.dtype), 1 - beta2)
    step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt()
    scaled_sq_sum = (v_mean * red_dim_size) * step_size.float().square()
    v_norm_new = scaled_sq_sum.sum(dim=(-2, -1), keepdim=True).sqrt()
    final_scale = step_size * (v_norm / v_norm_new.clamp_min(1e-10))
    g = g * final_scale.to(g.dtype)
    # Cautious weight decay + parameter update
    lr = lr_t.to(g.dtype)
    wd = wd_t.to(g.dtype)
    mask = (g * stacked_params) >= 0
    stacked_params.sub_(lr * g + lr * wd * stacked_params * mask)


class MuonAdamW(torch.optim.Optimizer):
    """Combined optimizer: Muon for 2D matrix params, AdamW for others."""

    def __init__(self, param_groups):
        super().__init__(param_groups, defaults={})
        # 0-D CPU tensors to avoid torch.compile recompilation when values change
        self._adamw_step_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta1_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_eps_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._adamw_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_momentum_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_lr_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_wd_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")
        self._muon_beta2_t = torch.tensor(0.0, dtype=torch.float32, device="cpu")

    def _step_adamw(self, group):
        for p in group['params']:
            if not isinstance(p, torch.Tensor):
                continue
            if p.grad is None:
                continue
            grad = p.grad
            state = self.state[p]
            if not state:
                state['step'] = 0
                state['exp_avg'] = torch.zeros_like(p)
                state['exp_avg_sq'] = torch.zeros_like(p)
            state['step'] += 1
            self._adamw_step_t.fill_(state['step'])
            self._adamw_lr_t.fill_(group['lr'])
            self._adamw_beta1_t.fill_(group['betas'][0])
            self._adamw_beta2_t.fill_(group['betas'][1])
            self._adamw_eps_t.fill_(group['eps'])
            self._adamw_wd_t.fill_(group['weight_decay'])
            adamw_step_fused(p, grad, state['exp_avg'], state['exp_avg_sq'],
                            self._adamw_step_t, self._adamw_lr_t, self._adamw_beta1_t,
                            self._adamw_beta2_t, self._adamw_eps_t, self._adamw_wd_t)

    def _step_muon(self, group):
        params = [p for p in group['params'] if isinstance(p, torch.Tensor)]
        if not params:
            return
            
        active_indices = [i for i, p in enumerate(params) if p.grad is not None]
        if not active_indices:
            return
            
        anchor_param = params[0]
        state = self.state[anchor_param]
        num_params = len(params)
        shape, device, dtype = anchor_param.shape, anchor_param.device, anchor_param.dtype
        
        if "momentum_buffer" not in state:
            state["momentum_buffer"] = torch.zeros(num_params, *shape, dtype=dtype, device=device)
        if "second_momentum_buffer" not in state:
            state_shape = (num_params, shape[-2], 1) if shape[-2] >= shape[-1] else (num_params, 1, shape[-1])
            state["second_momentum_buffer"] = torch.zeros(state_shape, dtype=dtype, device=device)
            
        red_dim = -1 if shape[-2] >= shape[-1] else -2
        
        if len(active_indices) == num_params:
            stacked_grads = torch.stack([p.grad for p in params])
            stacked_params = torch.stack(params)
            momentum_buffer = state["momentum_buffer"]
            second_momentum_buffer = state["second_momentum_buffer"]
            update_state = False
            active_params = params
        else:
            active_params = [params[i] for i in active_indices]
            stacked_grads = torch.stack([p.grad for p in active_params])
            stacked_params = torch.stack(active_params)
            active_indices_tensor = torch.tensor(active_indices, device=device, dtype=torch.long)
            momentum_buffer = state["momentum_buffer"][active_indices_tensor]
            second_momentum_buffer = state["second_momentum_buffer"][active_indices_tensor]
            update_state = True
            
        self._muon_momentum_t.fill_(group["momentum"])
        self._muon_beta2_t.fill_(group["beta2"] if group["beta2"] is not None else 0.0)
        self._muon_lr_t.fill_(group["lr"] * max(1.0, shape[-2] / shape[-1])**0.5)
        self._muon_wd_t.fill_(group["weight_decay"])
        
        muon_step_fused(stacked_grads, stacked_params,
                        momentum_buffer, second_momentum_buffer,
                        self._muon_momentum_t, self._muon_lr_t, self._muon_wd_t,
                        self._muon_beta2_t, group["ns_steps"], red_dim)
                        
        torch._foreach_copy_(active_params, list(stacked_params.unbind(0)))
        
        if update_state:
            state["momentum_buffer"][active_indices_tensor] = momentum_buffer
            state["second_momentum_buffer"][active_indices_tensor] = second_momentum_buffer

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            if group['kind'] == 'adamw':
                self._step_adamw(group)
            elif group['kind'] == 'muon':
                self._step_muon(group)

def _is_no_decay_param(param: nn.Parameter, param_name: str) -> bool:
    """Check if parameter should not have weight decay"""
    param_name_lower = param_name.lower()

    if param_name.endswith(".bias"):
        return True
    
    if "norm" in param_name_lower:
        return True

    no_decay_keywords = [
        "shared",
        "bias",
        "layer_norm",
        "LayerNorm",
        "embedding",
        "embed_tokens",
        "embed_positions",
        "lm_head",
        "embedding_layer_norm",
        "final_layer_norm",
        "self_attn_layer_norm",
        "cross_attention_layer_norm",
        "ffn_layer_norm",
        "residual_layer_norm",
        "depthwise_layer_norm",
    ]
    return any(keyword.lower() in param_name_lower for keyword in no_decay_keywords)


ParamEntry = Union[nn.Parameter, Tuple[str, nn.Parameter]]


def _param_from_entry(entry: ParamEntry) -> nn.Parameter:
    return entry[1] if isinstance(entry, tuple) else entry


def _normalize_param_entries(param_entries: List[ParamEntry]) -> Tuple[List[nn.Parameter], List[Optional[str]]]:
    params = []
    names = []
    for entry in param_entries:
        if isinstance(entry, tuple):
            names.append(entry[0])
            params.append(entry[1])
        else:
            names.append(None)
            params.append(entry)
    return params, names


def _is_muon_excluded_by_name(param_name: Optional[str]) -> bool:
    """Keep embeddings and lm_head on AdamW even when their tensors are 2D."""
    if not param_name:
        return False
    param_name_lower = param_name.lower()
    adamw_only_keywords = (
        "shared",
        "embedding",
        "embed_tokens",
        "embed_positions",
        "lm_head",
    )
    return any(keyword in param_name_lower for keyword in adamw_only_keywords)


def _collect_params_by_pattern(
    model: nn.Module,
    pattern: str,
    requires_grad_only: bool = True
) -> Tuple[List[ParamEntry], List[ParamEntry]]:
    """
    Collect parameters matching a pattern, separated into decay/no_decay groups.
    
    Args:
        model: The model to collect parameters from
        pattern: String pattern to match in parameter names
        requires_grad_only: Only collect parameters with requires_grad=True
        
    Returns:
        Tuple of (decay_params, no_decay_params)
    """
    decay_params = []
    no_decay_params = []
    
    for name, param in model.named_parameters():
        if requires_grad_only and not param.requires_grad:
            continue
        
        if pattern not in name:
            continue
        
        if _is_no_decay_param(param, name):
            no_decay_params.append((name, param))
        else:
            decay_params.append((name, param))
    
    return decay_params, no_decay_params


def _add_param_group(
    param_groups: List[dict],
    params: List[ParamEntry],
    lr: float,
    weight_decay: float,
    name: str,
    initial_lr: Optional[float] = None
):
    """
    Add a parameter group to the list if params is not empty.
    
    Args:
        param_groups: List to append parameter group to
        params: List of parameters or (name, parameter) tuples
        lr: Learning rate
        weight_decay: Weight decay value
        name: Name for logging
        initial_lr: Initial learning rate (for scheduler compatibility)
    """
    params, param_names = _normalize_param_entries(params)
    if params:
        group = {
            "params": params,
            "param_names": param_names,
            "lr": lr,
            "weight_decay": weight_decay,
            "name": name
        }
        if initial_lr is not None:
            group["initial_lr"] = initial_lr
        group["initial_weight_decay"] = weight_decay
        param_groups.append(group)


def _convert_to_muon_adamw_groups(param_groups: List[dict], config: TrainingConfig) -> List[dict]:
    """Split groups into Muon (2D) and AdamW (others), preserving LR/WD metadata."""
    muon_momentum = config.muon_betas[0]
    muon_beta2 = config.muon_betas[1]
    converted_groups = []
    for base_group in param_groups:
        base_params = base_group["params"]
        base_names = base_group.get("param_names")
        if base_names is None:
            base_names = [None] * len(base_params)
        named_params = [
            (base_names[idx] if idx < len(base_names) else None, param)
            for idx, param in enumerate(base_params)
            if param.requires_grad
        ]
        if not named_params:
            continue

        adamw_named_params = [
            (param_name, param)
            for param_name, param in named_params
            if param.ndim != 2 or _is_muon_excluded_by_name(param_name)
        ]
        matrix_named_params = [
            (param_name, param)
            for param_name, param in named_params
            if param.ndim == 2 and not _is_muon_excluded_by_name(param_name)
        ]

        if adamw_named_params:
            adamw_group = {
                "kind": "adamw",
                "params": [param for _, param in adamw_named_params],
                "param_names": [param_name for param_name, _ in adamw_named_params],
                "lr": base_group["lr"],
                "betas": (config.adam_beta1, config.adam_beta2),
                "eps": config.adam_eps,
                "weight_decay": base_group["weight_decay"],
                "name": f'{base_group.get("name", "group")}_adamw',
            }
            if "initial_lr" in base_group:
                adamw_group["initial_lr"] = base_group["initial_lr"]
            if "initial_weight_decay" in base_group:
                adamw_group["initial_weight_decay"] = base_group["initial_weight_decay"]
            converted_groups.append(adamw_group)

        matrix_groups_by_shape: Dict[Tuple[int, ...], List[Tuple[Optional[str], nn.Parameter]]] = {}
        for param_name, param in matrix_named_params:
            matrix_groups_by_shape.setdefault(tuple(param.shape), []).append((param_name, param))

        for shape in sorted(matrix_groups_by_shape.keys()):
            shape_named_params = matrix_groups_by_shape[shape]
            muon_group = {
                "kind": "muon",
                "params": [param for _, param in shape_named_params],
                "param_names": [param_name for param_name, _ in shape_named_params],
                "lr": base_group["lr"],
                "momentum": muon_momentum,
                "ns_steps": config.muon_ns_steps,
                "beta2": muon_beta2,
                "weight_decay": base_group["weight_decay"],
                "name": f'{base_group.get("name", "group")}_muon_{shape[0]}x{shape[1]}',
            }
            if "initial_lr" in base_group:
                muon_group["initial_lr"] = base_group["initial_lr"]
            if "initial_weight_decay" in base_group:
                muon_group["initial_weight_decay"] = base_group["initial_weight_decay"]
            converted_groups.append(muon_group)

    return converted_groups


def _build_muon_optimizer(param_groups: List[dict], config: TrainingConfig) -> "MuonAdamW":
    """Create MuonAdamW from legacy param groups."""
    converted_groups = _convert_to_muon_adamw_groups(param_groups, config)
    optimizer = MuonAdamW(converted_groups)
    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
        group.setdefault("initial_weight_decay", group.get("weight_decay", 0.0))
    return optimizer


def _build_optimizer(param_groups: List[dict], config: TrainingConfig) -> torch.optim.Optimizer:
    """Create optimizer based on config.optimizer_type.
    
    Args:
        param_groups: Standard param groups (with 'params', 'lr', 'weight_decay', 'name')
        config: Training configuration with optimizer_type field
        
    Returns:
        MuonAdamW if optimizer_type == 'muon_adamw', else standard AdamW
    """
    opt_type = getattr(config, "optimizer_type", "muon_adamw")
    if opt_type == "muon_adamw":
        logger.info("Building MuonAdamW optimizer (Muon for 2D matrices, AdamW for rest)")
        return _build_muon_optimizer(param_groups, config)
    elif opt_type == "adamw":
        logger.info("Building standard AdamW optimizer")
        # Strip param_names before passing to AdamW (it doesn't understand this key)
        for group in param_groups:
            group.pop("param_names", None)
        optimizer = torch.optim.AdamW(
            param_groups,
            betas=(config.adam_beta1, config.adam_beta2),
            eps=config.adam_eps,
        )
        for group in optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
            group.setdefault("initial_weight_decay", group.get("weight_decay", 0.0))
        return optimizer
    else:
        raise ValueError(f"Unknown optimizer_type: {opt_type!r}. Must be 'adamw' or 'muon_adamw'.")


def _add_param_group_to_optimizer(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    params: List[ParamEntry],
    lr: float,
    initial_lr: float,
    weight_decay: float,
    name: str,
) -> int:
    """Add param group(s) compatible with either AdamW or MuonAdamW."""
    if not params:
        return 0
    params, param_names = _normalize_param_entries(params)

    if isinstance(optimizer, MuonAdamW):
        template_group = {
            "params": params,
            "param_names": param_names,
            "lr": lr,
            "initial_lr": initial_lr,
            "weight_decay": weight_decay,
            "initial_weight_decay": weight_decay,
            "name": name,
        }
        for group in _convert_to_muon_adamw_groups([template_group], config):
            optimizer.add_param_group(group)
        return len(params)

    optimizer.add_param_group({
        "params": params,
        "lr": lr,
        "initial_lr": initial_lr,
        "weight_decay": weight_decay,
        "initial_weight_decay": weight_decay,
        "name": name,
    })
    return len(params)


def _create_encoder_layerwise_param_groups(model: nn.Module, config: TrainingConfig, encoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise learning rate decay for encoder"""
    param_groups = []
    
    # Organize encoder parameters by layer
    encoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    other_encoder_params = {"decay": [], "no_decay": []}  # feature_projection, adapter, etc.
    
    # Get number of encoder layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24  # default
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            # Check if it's a layer parameter
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append((name, param))
            else:
                # Other encoder params (feature_projection, adapter, etc.)
                other_encoder_params[param_key].append((name, param))
    
    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        # Higher layers get higher LR
        layer_lr = encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, _get_scope_weight_decay(config, "speech_encoder"), f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
        
        logger.info(f"  Encoder layer {layer_idx}: lr={layer_lr:.2e} (base={encoder_lr:.2e}, decay_rate={config.layer_wise_lr_decay_rate})")
    
    # Add other encoder params (use top layer LR)
    _add_param_group(param_groups, other_encoder_params["decay"], encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], encoder_lr, 0.0, "encoder_other_no_decay")
    
    return param_groups


def _create_stage_b_layerwise_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise LR for Stage B (encoder + unfrozen decoder layers)"""
    param_groups = []
    
    # Organize parameters by type and layer
    encoder_layer_params = {}
    other_encoder_params = {"decay": [], "no_decay": []}
    decoder_layer_params = {}
    other_decoder_params = {"decay": [], "no_decay": []}
    
    # Get number of layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24
    
    num_decoder_layers = len(model.text_decoder.layers) if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append((name, param))
            else:
                other_encoder_params[param_key].append((name, param))
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                decoder_layer_params[layer_idx][param_key].append((name, param))
        elif "lm_head" in name or "text_decoder" in name:
            other_decoder_params[param_key].append((name, param))
    
    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr = config.encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, _get_scope_weight_decay(config, "speech_encoder"), f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
    
    # Add other encoder params
    _add_param_group(param_groups, other_encoder_params["decay"], config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], config.encoder_lr, 0.0, "encoder_other_no_decay")
    
    # Add decoder layer params with layer-wise LR (only for unfrozen layers)
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr = decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["decay"],
            layer_lr, _get_scope_weight_decay(config, "text_decoder"), f"decoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"decoder_layer_{layer_idx}_no_decay"
        )
        logger.info(f"  Decoder layer {layer_idx}: lr={layer_lr:.2e} (base={decoder_lr:.2e})")
    
    # Add other decoder params
    _add_param_group(param_groups, other_decoder_params["decay"], decoder_lr, _get_scope_weight_decay(config, "text_decoder"), "decoder_other_decay")
    _add_param_group(param_groups, other_decoder_params["no_decay"], decoder_lr, 0.0, "decoder_other_no_decay")
    
    return param_groups


def create_optimizer_stage_a(model: nn.Module, config: TrainingConfig, lr: Optional[float] = None) -> torch.optim.Optimizer:
    """
    Create optimizer for Stage A (encoder-only training).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override learning rate (if None, uses config.encoder_lr)
        
    Returns:
        Optimizer (MuonAdamW or AdamW based on config.optimizer_type)
    """
    if lr is None:
        lr = config.encoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        # Layer-wise learning rate decay for encoder
        param_groups = _create_encoder_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage A optimizer with layer-wise LR decay: encoder_top_lr={lr:.2e}")
    else:
        # Standard: all encoder params with same LR
        encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "", requires_grad_only=True)
        _add_param_group(param_groups, encoder_decay, lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay")
        _add_param_group(param_groups, encoder_no_decay, lr, 0.0, "encoder_no_decay")
        logger.info(f"Stage A optimizer: encoder_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")
    
    return _build_optimizer(param_groups, config)


def create_optimizer_stage_b(model: nn.Module, config: TrainingConfig, lr: Optional[float] = None) -> torch.optim.Optimizer:
    """
    Create optimizer for Stage B (encoder + top decoder layers).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override decoder learning rate (if None, uses config.decoder_lr)
        
    Returns:
        Optimizer (MuonAdamW or AdamW based on config.optimizer_type)
    """
    if lr is None:
        lr = config.decoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        param_groups = _create_stage_b_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage B optimizer with layer-wise LR decay: encoder_top_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    else:
        encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "speech_encoder")
        decoder_decay, decoder_no_decay = _collect_params_by_pattern(model, "")
        
        encoder_params_set = {id(_param_from_entry(entry)) for entry in encoder_decay + encoder_no_decay}
        decoder_decay = [entry for entry in decoder_decay if id(_param_from_entry(entry)) not in encoder_params_set]
        decoder_no_decay = [entry for entry in decoder_no_decay if id(_param_from_entry(entry)) not in encoder_params_set]
        
        _add_param_group(param_groups, encoder_decay, config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay")
        _add_param_group(param_groups, encoder_no_decay, config.encoder_lr, 0.0, "encoder_no_decay")
        
        _add_param_group(param_groups, decoder_decay, lr, _get_scope_weight_decay(config, "text_decoder"), "decoder_top_decay")
        _add_param_group(param_groups, decoder_no_decay, lr, 0.0, "decoder_top_no_decay")
        logger.info(f"Stage B optimizer: encoder_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")

    logger.info("="*80)
    logger.info("INFO: Stage B Optimizer Learning Rates")
    logger.info("="*80)
    logger.info(f"  config.encoder_lr: {config.encoder_lr:.2e}")
    logger.info(f"  config.decoder_lr: {config.decoder_lr:.2e}")
    logger.info(f"  decoder_top_lr (used): {lr:.2e}")
    logger.info(f"  use_layer_wise_lr_decay: {config.use_layer_wise_lr_decay}")
    logger.info("="*80)
    
    return _build_optimizer(param_groups, config)


def create_optimizer_stage_c(
    model: nn.Module,
    config: TrainingConfig,
    lr: Optional[float] = None
) -> torch.optim.Optimizer:
    """
    Create optimizer for Stage C (full model training with optional layer-wise LR decay).
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        lr: Override decoder learning rate (if None, uses config.decoder_lr)
        
    Returns:
        Optimizer (MuonAdamW or AdamW based on config.optimizer_type)
    """
    if lr is None:
        lr = config.decoder_lr
    
    param_groups = []
    
    if config.use_layer_wise_lr_decay:
        # Layer-wise learning rate decay (higher LR for top layers)
        param_groups = _create_layerwise_param_groups(model, config, lr)
        logger.info(f"Stage C optimizer with layer-wise LR decay: encoder_lr={config.encoder_lr:.2e}, decoder_top_lr={lr:.2e}")
    else:
        # Standard: encoder + all decoder with two different LRs
        param_groups = _create_standard_param_groups(model, config, lr)
        logger.info(f"Stage C optimizer: encoder_lr={config.encoder_lr:.2e}, decoder_full_lr={lr:.2e}")
    
    logger.info(f"Adam config: betas=({config.adam_beta1}, {config.adam_beta2}), eps={config.adam_eps}")
    logger.info(f"Created optimizer with {len(param_groups)} parameter groups")
    
    return _build_optimizer(param_groups, config)


def _create_layerwise_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create parameter groups with layer-wise learning rate decay for Stage C"""
    param_groups = []
    
    # Organize parameters by type and layer
    encoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    other_encoder_params = {"decay": [], "no_decay": []}
    decoder_layer_params = {}  # key: layer_idx, value: {decay: [], no_decay: []}
    lm_head_params = {"decay": [], "no_decay": []}
    
    # Get number of layers
    if hasattr(model, 'speech_encoder') and hasattr(model.speech_encoder, 'encoder'):
        if hasattr(model.speech_encoder.encoder, 'layers'):
            num_encoder_layers = len(model.speech_encoder.encoder.layers)
        else:
            num_encoder_layers = getattr(model.speech_encoder.config, 'speech_encoder_layers', 24)
    else:
        num_encoder_layers = 24
    
    num_decoder_layers = len(model.text_decoder.layers) if hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        
        is_no_decay = _is_no_decay_param(param, name)
        param_key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            # Check if it's a layer parameter
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                encoder_layer_params[layer_idx][param_key].append((name, param))
            else:
                # Other encoder params (feature_projection, adapter, etc.)
                other_encoder_params[param_key].append((name, param))
        elif "lm_head" in name:
            lm_head_params[param_key].append((name, param))
        elif "text_decoder.layers" in name:
            # Extract layer index
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {"decay": [], "no_decay": []}
                decoder_layer_params[layer_idx][param_key].append((name, param))
    
    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr = config.encoder_lr * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["decay"],
            layer_lr, _get_scope_weight_decay(config, "speech_encoder"), f"encoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, encoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"encoder_layer_{layer_idx}_no_decay"
        )
        logger.info(f"  Encoder layer {layer_idx}: lr={layer_lr:.2e} (base={config.encoder_lr:.2e})")
    
    # Add other encoder params (use top layer LR)
    _add_param_group(param_groups, other_encoder_params["decay"], config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_other_decay")
    _add_param_group(param_groups, other_encoder_params["no_decay"], config.encoder_lr, 0.0, "encoder_other_no_decay")
    
    # Add decoder layer params with layer-wise LR
    for layer_idx in sorted(decoder_layer_params.keys()):
        # Higher layers get higher LR
        layer_lr = decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["decay"],
            layer_lr, _get_scope_weight_decay(config, "text_decoder"), f"decoder_layer_{layer_idx}_decay"
        )
        _add_param_group(
            param_groups, decoder_layer_params[layer_idx]["no_decay"],
            layer_lr, 0.0, f"decoder_layer_{layer_idx}_no_decay"
        )
    
    # Add lm_head params
    _add_param_group(param_groups, lm_head_params["decay"], decoder_lr, _get_scope_weight_decay(config, "text_decoder"), "lm_head_decay")
    _add_param_group(param_groups, lm_head_params["no_decay"], decoder_lr, 0.0, "lm_head_no_decay")
    
    return param_groups


def _create_standard_param_groups(model: nn.Module, config: TrainingConfig, decoder_lr: float) -> List[dict]:
    """Create standard parameter groups (encoder vs decoder)"""
    param_groups = []
    
    encoder_decay, encoder_no_decay = _collect_params_by_pattern(model, "speech_encoder")
    
    # All other params are decoder/lm_head
    decoder_decay, decoder_no_decay = _collect_params_by_pattern(model, "")
    encoder_params_set = {id(_param_from_entry(entry)) for entry in encoder_decay + encoder_no_decay}
    decoder_decay = [entry for entry in decoder_decay if id(_param_from_entry(entry)) not in encoder_params_set]
    decoder_no_decay = [entry for entry in decoder_no_decay if id(_param_from_entry(entry)) not in encoder_params_set]
    
    # Add encoder params
    _add_param_group(param_groups, encoder_decay, config.encoder_lr, _get_scope_weight_decay(config, "speech_encoder"), "encoder_decay")
    _add_param_group(param_groups, encoder_no_decay, config.encoder_lr, 0.0, "encoder_no_decay")
    
    # Add decoder params
    _add_param_group(param_groups, decoder_decay, decoder_lr, _get_scope_weight_decay(config, "text_decoder"), "decoder_full_decay")
    _add_param_group(param_groups, decoder_no_decay, decoder_lr, 0.0, "decoder_full_no_decay")
    
    return param_groups


def create_optimizer(
    model: nn.Module,
    config: TrainingConfig,
    stage: str = "A",
    lr: Optional[float] = None
) -> torch.optim.Optimizer:
    """
    Create optimizer for specific training stage.
    
    Args:
        model: The model (possibly FSDP-wrapped)
        config: Training configuration
        stage: Training stage ("A", "B", or "C")
        lr: Override learning rate (if None, uses config default for stage)
        
    Returns:
        AdamW optimizer
    """
    if stage == "A":
        return create_optimizer_stage_a(model, config, lr)
    elif stage == "B":
        return create_optimizer_stage_b(model, config, lr)
    elif stage == "C":
        return create_optimizer_stage_c(model, config, lr)
    else:
        raise ValueError(f"Unknown stage: {stage}. Must be 'A', 'B', or 'C'")


def add_new_param_groups_to_optimizer(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    config: TrainingConfig,
    stage: str,
    current_lr_multiplier: float,
    round_idx: Optional[int] = None
) -> int:
    """
    Add new trainable parameters to existing optimizer when unfreezing layers.
    
    Args:
        optimizer: Existing optimizer
        model: The model
        config: Training config
        stage: Current stage ("B" or "C")
        current_lr_multiplier: Current LR multiplier from scheduler
        round_idx: Optional round index for Stage B
    
    Returns:
        Number of new parameters added
    """
    # Get current params already in optimizer
    existing_params = set()
    for group in optimizer.param_groups:
        existing_params.update(group['params'])
    
    # Collect new params as (name, param) tuples
    new_params = [(name, param) for name, param in model.named_parameters() 
                  if param.requires_grad and param not in existing_params]
    
    if not new_params:
        logger.info("No new trainable parameters found to add to optimizer.")
        return 0
    
    added_count = 0
    
    # Apply layer-wise LR decay if enabled
    if config.use_layer_wise_lr_decay:
        if stage == "A":
            added_count = _add_encoder_layerwise_params(optimizer, config, new_params, current_lr_multiplier)
        elif stage == "B":
            added_count = _add_stage_b_layerwise_params(optimizer, config, new_params, current_lr_multiplier)
        elif stage == "C":
            added_count = _add_layerwise_params(optimizer, model, config, new_params, current_lr_multiplier)
        else:
            added_count = _add_standard_params(optimizer, config, new_params, stage, current_lr_multiplier)
    else:
        # Standard (non-layerwise) addition
        added_count = _add_standard_params(optimizer, config, new_params, stage, current_lr_multiplier)
    
    logger.info(f"✓ Total new parameters added to optimizer: {added_count}")
    return added_count


def _add_layerwise_params(
    optimizer: torch.optim.Optimizer,
    model: nn.Module,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new parameters with layer-wise LR decay"""
    logger.info(f"Stage C: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    # Separate params by type and layer
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    decoder_layer_params = {}
    other_decoder_params = {'decay': [], 'no_decay': []}
    
    # Get number of layers
    num_encoder_layers = 24  # default, will be inferred from params
    num_decoder_layers = len(model.text_decoder.layers) if model is not None and hasattr(model, 'text_decoder') and hasattr(model.text_decoder, 'layers') else 24
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append((name, param))
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append((name, param))
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                decoder_layer_params[layer_idx][key].append((name, param))
            else:
                other_decoder_params[key].append((name, param))
        else:
            other_decoder_params[key].append((name, param))
    
    added_count = 0
    
    # Add encoder layer params with layer-wise LR
    encoder_lr_base = config.encoder_lr
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    config,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added encoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other encoder params
    encoder_other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                other_encoder_params[key],
                encoder_other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    # Add decoder layer params with layer-wise LR
    base_decoder_lr = config.decoder_lr
    
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr_base = base_decoder_lr * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if decoder_layer_params[layer_idx][key]:
                wd = _get_scope_weight_decay(config, "text_decoder") if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    config,
                    decoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"decoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added decoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other decoder params (lm_head, etc.)
    other_lr_adjusted = base_decoder_lr * current_multiplier
    
    for key in ['decay', 'no_decay']:
        if other_decoder_params[key]:
            wd = _get_scope_weight_decay(config, "text_decoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                other_decoder_params[key],
                other_lr_adjusted,
                base_decoder_lr,
                wd,
                f"decoder_other_{key}",
            )
    
    return added_count


def _add_standard_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    stage: str,
    current_multiplier: float
) -> int:
    """Add new parameters with standard (non-layerwise) LR or layerwise if enabled"""
    if config.use_layer_wise_lr_decay:
        # Use layer-wise LR even when adding params incrementally
        if stage == "A":
            return _add_encoder_layerwise_params(optimizer, config, new_params, current_multiplier)
        elif stage == "B":
            return _add_stage_b_layerwise_params(optimizer, config, new_params, current_multiplier)
        elif stage == "C":
            # Already handled by _add_layerwise_params
            return _add_layerwise_params(optimizer, None, config, new_params, current_multiplier)
    
    # Standard (non-layerwise) addition
    logger.info(f"Stage {stage}: Standard param addition (current multiplier: {current_multiplier:.4f})")
    
    # Simple separation: encoder vs decoder
    encoder_params = {'decay': [], 'no_decay': []}
    decoder_params = {'decay': [], 'no_decay': []}
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            encoder_params[key].append((name, param))
        else:
            decoder_params[key].append((name, param))
    
    # Determine base LR
    encoder_lr_base = config.encoder_lr
    decoder_lr_base = config.decoder_lr
    
    # Adjust with current multiplier
    encoder_lr_adjusted = encoder_lr_base * current_multiplier
    decoder_lr_adjusted = decoder_lr_base * current_multiplier
    
    added_count = 0
    
    # Add encoder params
    for key in ['decay', 'no_decay']:
        if encoder_params[key]:
            wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                encoder_params[key],
                encoder_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_{key}",
            )
    
    # Add decoder params
    for key in ['decay', 'no_decay']:
        if decoder_params[key]:
            wd = _get_scope_weight_decay(config, "text_decoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                decoder_params[key],
                decoder_lr_adjusted,
                decoder_lr_base,
                wd,
                f"decoder_{key}",
            )
    
    logger.info(f"Added {added_count} params - Encoder: base={encoder_lr_base:.2e}/current={encoder_lr_adjusted:.2e}, "
                f"Decoder: base={decoder_lr_base:.2e}/current={decoder_lr_adjusted:.2e}")
    
    # DEBUG: Print detailed LR information for Stage B
    if stage == "B":
        logger.info("="*80)
        logger.info("🔍 DEBUG: Stage B Decoder Learning Rate Verification")
        logger.info("="*80)
        logger.info(f"  config.decoder_lr: {config.decoder_lr:.2e}")
        logger.info(f"  decoder_lr_base: {decoder_lr_base:.2e}")
        logger.info(f"  decoder_lr_adjusted (with multiplier {current_multiplier:.4f}): {decoder_lr_adjusted:.2e}")
        logger.info(f"  Number of decoder params added: {sum(len(decoder_params[k]) for k in decoder_params)}")
        logger.info("="*80)
    
    return added_count


def _add_encoder_layerwise_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new encoder parameters with layer-wise LR"""
    logger.info(f"Stage A: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    
    # Get number of encoder layers
    num_encoder_layers = 24  # default, will be inferred from params if possible
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append((name, param))
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append((name, param))
    
    added_count = 0
    encoder_lr_base = config.encoder_lr
    
    # Add encoder layer params with layer-wise LR
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    config,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added encoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other encoder params
    other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                other_encoder_params[key],
                other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    return added_count


def _add_stage_b_layerwise_params(
    optimizer: torch.optim.Optimizer,
    config: TrainingConfig,
    new_params: List[Tuple[str, nn.Parameter]],
    current_multiplier: float
) -> int:
    """Add new parameters for Stage B with layer-wise LR"""
    logger.info(f"Stage B: Applying layer-wise LR decay (current multiplier: {current_multiplier:.4f})")
    
    encoder_layer_params = {}
    other_encoder_params = {'decay': [], 'no_decay': []}
    decoder_layer_params = {}
    other_decoder_params = {'decay': [], 'no_decay': []}
    
    num_encoder_layers = 24
    num_decoder_layers = 24
    
    for name, param in new_params:
        is_no_decay = _is_no_decay_param(param, name)
        key = "no_decay" if is_no_decay else "decay"
        
        if "speech_encoder" in name:
            match = re.search(r'speech_encoder\.encoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in encoder_layer_params:
                    encoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                encoder_layer_params[layer_idx][key].append((name, param))
                num_encoder_layers = max(num_encoder_layers, layer_idx + 1)
            else:
                other_encoder_params[key].append((name, param))
        elif "text_decoder.layers" in name:
            match = re.search(r'text_decoder\.layers\.(\d+)', name)
            if match:
                layer_idx = int(match.group(1))
                if layer_idx not in decoder_layer_params:
                    decoder_layer_params[layer_idx] = {'decay': [], 'no_decay': []}
                decoder_layer_params[layer_idx][key].append((name, param))
                num_decoder_layers = max(num_decoder_layers, layer_idx + 1)
            else:
                other_decoder_params[key].append((name, param))
        else:
            other_decoder_params[key].append((name, param))
    
    added_count = 0
    
    # Add encoder layer params
    encoder_lr_base = config.encoder_lr
    for layer_idx in sorted(encoder_layer_params.keys()):
        layer_lr_base = encoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_encoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if encoder_layer_params[layer_idx][key]:
                wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    config,
                    encoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"encoder_layer_{layer_idx}_{key}",
                )
    
    # Add other encoder params
    encoder_other_lr_adjusted = encoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_encoder_params[key]:
            wd = _get_scope_weight_decay(config, "speech_encoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                other_encoder_params[key],
                encoder_other_lr_adjusted,
                encoder_lr_base,
                wd,
                f"encoder_other_{key}",
            )
    
    # Add decoder layer params
    decoder_lr_base = config.decoder_lr
    for layer_idx in sorted(decoder_layer_params.keys()):
        layer_lr_base = decoder_lr_base * (config.layer_wise_lr_decay_rate ** (num_decoder_layers - 1 - layer_idx))
        layer_lr_adjusted = layer_lr_base * current_multiplier
        
        for key in ['decay', 'no_decay']:
            if decoder_layer_params[layer_idx][key]:
                wd = _get_scope_weight_decay(config, "text_decoder") if key == 'decay' else 0.0
                added_count += _add_param_group_to_optimizer(
                    optimizer,
                    config,
                    decoder_layer_params[layer_idx][key],
                    layer_lr_adjusted,
                    layer_lr_base,
                    wd,
                    f"decoder_layer_{layer_idx}_{key}",
                )
        
        logger.info(f"Added decoder layer {layer_idx} - base_lr={layer_lr_base:.2e}, current_lr={layer_lr_adjusted:.2e}")
    
    # Add other decoder params
    decoder_other_lr_adjusted = decoder_lr_base * current_multiplier
    for key in ['decay', 'no_decay']:
        if other_decoder_params[key]:
            wd = _get_scope_weight_decay(config, "text_decoder") if key == 'decay' else 0.0
            added_count += _add_param_group_to_optimizer(
                optimizer,
                config,
                other_decoder_params[key],
                decoder_other_lr_adjusted,
                decoder_lr_base,
                wd,
                f"decoder_other_{key}",
            )
    
    return added_count