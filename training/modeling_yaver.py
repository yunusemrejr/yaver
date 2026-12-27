#!/usr/bin/env python3
"""YAVER HuggingFace-compatible Looped Transformer & DynamicLoRA Modeling Package.

Implements the exact architecture specified in docs/YVR_FORMAT.md:
- Base backbone: HuggingFaceTB/SmolLM3-3B (36 layers, hidden=2048, intermediate=11008,
  16 Q heads, 4 KV heads, head_dim=128, vocab=128256, tied embeddings, 3:1 RoPE/NoPE,
  rms_norm_eps=1e-6, rope_theta=5000000.0).
- LoopedRecurrentCore: wraps layers [loop_start, loop_end) (default 14..19) with:
    loop.step_embed   [max_loop_steps, hidden_size]
    loop.gate_alpha   [hidden_size]                 (zero-init)
    loop.bridge_norm  [hidden_size]                 (ones-init)
    loop.bridge_down  [bridge_dim, hidden_size]
    loop.bridge_up    [hidden_size, bridge_dim]     (zero-init)
  Pass 0: h = h_in + step_embed[0] -> layers[loop_start..loop_end-1] (KV slot 0) -> h_0
  Pass 1: h_ref = h_0 + bridge_up(silu(bridge_down(rmsnorm(h_0, bridge_norm)))) + step_embed[1]
          -> layers[loop_start..loop_end-1] (KV slot 1) -> h_1
  Fuse:   h_out = h_0 + tanh(gate_alpha) * (h_1 - h_0)
- ParallelLoRALinear: rank=16, alpha=32, single training adapter or parallel weighted blend.
- YaverNeuralEngines: RouterEngine (2064->128->10), LoopControllerEngine (2064->64->1),
  TelemetryQualityEngine (2064->64->4) with exact tensor names eng.{router,loop,telemetry}.{w1,b1,w2,b2}.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

TARGET_PROJS: Tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "gate_proj",
    "up_proj",
    "down_proj",
)

FEATURE_DIM = 16


class YaverRMSNorm(nn.Module):
    """RMSNorm with FP32 variance accumulation matching SmolLM3 / docs/YVR_FORMAT.md."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size, dtype=torch.float32))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        out = xf * torch.rsqrt(var + self.eps)
        return (out * self.weight.float()).to(orig_dtype)


def _rmsnorm_functional(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    orig_dtype = x.dtype
    xf = x.float()
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = xf * torch.rsqrt(var + eps)
    return (out * weight.float()).to(orig_dtype)


class LoopedRecurrentCore(nn.Module):
    """Recurrent latent reasoning core wrapping layers [loop_start, loop_end)."""

    def __init__(
        self,
        hidden_size: int = 2048,
        bridge_dim: int = 256,
        loop_start: int = 14,
        loop_end: int = 20,
        max_loop_steps: int = 2,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if max_loop_steps < 1:
            raise ValueError(f"max_loop_steps must be >= 1, got {max_loop_steps}")
        if loop_end <= loop_start:
            raise ValueError(f"Invalid loop range [{loop_start}, {loop_end})")

        self.hidden_size = int(hidden_size)
        self.bridge_dim = int(bridge_dim)
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.max_loop_steps = int(max_loop_steps)
        self.rms_norm_eps = float(rms_norm_eps)

        # Exact names exported via state_dict_yvr(): loop.*
        step_init = torch.zeros(self.max_loop_steps, self.hidden_size, dtype=torch.float32)
        if self.max_loop_steps > 1:
            nn.init.normal_(step_init[1:], mean=0.0, std=1e-2)
        self.step_embed = nn.Parameter(step_init)
        self.gate_alpha = nn.Parameter(torch.zeros(self.hidden_size, dtype=torch.float32))
        self.bridge_norm = nn.Parameter(torch.ones(self.hidden_size, dtype=torch.float32))

        bridge_down = torch.empty(self.bridge_dim, self.hidden_size, dtype=torch.float32)
        nn.init.kaiming_uniform_(bridge_down, a=math.sqrt(5))
        self.bridge_down = nn.Parameter(bridge_down)
        self.bridge_up = nn.Parameter(torch.zeros(self.hidden_size, self.bridge_dim, dtype=torch.float32))

    def _bridge(self, h: torch.Tensor) -> torch.Tensor:
        orig_dtype = h.dtype
        normed = _rmsnorm_functional(h, self.bridge_norm, self.rms_norm_eps).float()
        mid = F.silu(F.linear(normed, self.bridge_down.float()))
        out = F.linear(mid, self.bridge_up.float())
        return out.to(orig_dtype)

    def _run_block(
        self,
        layers: Sequence[nn.Module],
        hidden_states: torch.Tensor,
        layer_fn: Callable[[nn.Module, torch.Tensor, Any], torch.Tensor],
        kv_slot: Any,
        use_grad_ckpt: bool,
    ) -> torch.Tensor:
        h = hidden_states
        for layer in layers:
            if use_grad_ckpt and self.training and torch.is_grad_enabled():
                h = grad_checkpoint(lambda x, l=layer: layer_fn(l, x, kv_slot), h, use_reentrant=False)
            else:
                h = layer_fn(layer, h, kv_slot)
        return h

    def forward(
        self,
        hidden_states: torch.Tensor,
        layers: Sequence[nn.Module],
        layer_fn: Callable[[nn.Module, torch.Tensor, Any], torch.Tensor],
        loop_steps: int = 2,
        past_key_values_0: Any = None,
        past_key_values_1: Any = None,
        use_grad_ckpt: bool = False,
    ) -> torch.Tensor:
        t = max(1, min(int(loop_steps), self.max_loop_steps))
        dtype = hidden_states.dtype

        # Pass 0: KV slot 0
        h_in = hidden_states + self.step_embed[0].to(dtype=dtype)
        h_0 = self._run_block(layers, h_in, layer_fn, past_key_values_0, use_grad_ckpt)
        if t == 1:
            return h_0

        # Pass 1: refined residual + step_embed[1], isolated KV slot 1
        h_ref = h_0 + self._bridge(h_0) + self.step_embed[1].to(dtype=dtype)
        h_1 = self._run_block(layers, h_ref, layer_fn, past_key_values_1, use_grad_ckpt)

        gate = torch.tanh(self.gate_alpha).to(dtype=dtype)
        return h_0 + gate * (h_1 - h_0)

    def state_dict_yvr(self) -> Dict[str, torch.Tensor]:
        """Return exact .yvr F32 tensor dictionary."""
        return {
            "loop.step_embed": self.step_embed.detach().float().cpu().contiguous(),
            "loop.gate_alpha": self.gate_alpha.detach().float().cpu().contiguous(),
            "loop.bridge_norm": self.bridge_norm.detach().float().cpu().contiguous(),
            "loop.bridge_down": self.bridge_down.detach().float().cpu().contiguous(),
            "loop.bridge_up": self.bridge_up.detach().float().cpu().contiguous(),
        }

    def load_state_dict_yvr(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            self.step_embed.copy_(sd["loop.step_embed"].to(self.step_embed.device, dtype=torch.float32))
            self.gate_alpha.copy_(sd["loop.gate_alpha"].to(self.gate_alpha.device, dtype=torch.float32))
            self.bridge_norm.copy_(sd["loop.bridge_norm"].to(self.bridge_norm.device, dtype=torch.float32))
            self.bridge_down.copy_(sd["loop.bridge_down"].to(self.bridge_down.device, dtype=torch.float32))
            self.bridge_up.copy_(sd["loop.bridge_up"].to(self.bridge_up.device, dtype=torch.float32))


class ParallelLoRALinear(nn.Module):
    """Frozen linear layer augmented with one or more parallel LoRA adapters."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 16,
        alpha: float = 32.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.in_features = int(base_layer.in_features)
        self.out_features = int(base_layer.out_features)
        self.default_rank = int(rank)
        self.default_alpha = float(alpha)
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        self.lora_A = nn.ParameterDict()
        self.lora_B = nn.ParameterDict()
        self.adapter_meta: Dict[str, Tuple[int, float]] = {}
        self.active_weights: Dict[str, float] = {}

    @property
    def weight(self) -> torch.Tensor:
        return self.base_layer.weight

    @property
    def bias(self) -> Optional[torch.Tensor]:
        return self.base_layer.bias

    def add_adapter(
        self,
        name: str,
        rank: Optional[int] = None,
        alpha: Optional[float] = None,
        activate: bool = True,
    ) -> None:
        r = int(rank if rank is not None else self.default_rank)
        a = float(alpha if alpha is not None else self.default_alpha)
        device = self.base_layer.weight.device
        dtype = torch.float32  # keep LoRA master weights FP32 for stable AdamW updates

        mat_a = torch.empty(r, self.in_features, device=device, dtype=dtype)
        nn.init.kaiming_uniform_(mat_a, a=math.sqrt(5))
        mat_b = torch.zeros(self.out_features, r, device=device, dtype=dtype)

        self.lora_A[name] = nn.Parameter(mat_a)
        self.lora_B[name] = nn.Parameter(mat_b)
        self.adapter_meta[name] = (r, a)
        if activate:
            self.active_weights = {name: 1.0}

    def set_active_adapter(self, name: Optional[str]) -> None:
        if name is None:
            self.active_weights = {}
        else:
            if name not in self.lora_A:
                raise KeyError(f"Unknown adapter: {name}")
            self.active_weights = {name: 1.0}

    def set_adapter_weights(self, weights: Dict[str, float]) -> None:
        for k in weights:
            if k not in self.lora_A:
                raise KeyError(f"Unknown adapter: {k}")
        self.active_weights = {k: float(v) for k, v in weights.items() if float(v) != 0.0}

    def set_trainable_adapter(self, name: Optional[str]) -> None:
        for k in self.lora_A:
            req = (name is not None and k == name)
            self.lora_A[k].requires_grad = req
            self.lora_B[k].requires_grad = req

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base_layer(x)
        if not self.active_weights:
            return out
        xd = self.dropout(x)
        delta_acc: Optional[torch.Tensor] = None
        for name, w in self.active_weights.items():
            r, alpha = self.adapter_meta[name]
            scaling = (alpha / r) * w
            a_param = self.lora_A[name]
            b_param = self.lora_B[name]
            comp_dtype = a_param.dtype if self.training and a_param.requires_grad else out.dtype
            low = F.linear(xd.to(comp_dtype), a_param.to(comp_dtype))
            upd = F.linear(low, b_param.to(comp_dtype)) * scaling
            delta_acc = upd if delta_acc is None else (delta_acc + upd)
        return out + delta_acc.to(out.dtype) if delta_acc is not None else out

    def export_adapter_tensors(self, name: str, layer_idx: int, proj_name: str) -> Dict[str, torch.Tensor]:
        return {
            f"L{layer_idx}.{proj_name}.A": self.lora_A[name].detach().float().cpu().contiguous(),
            f"L{layer_idx}.{proj_name}.B": self.lora_B[name].detach().float().cpu().contiguous(),
        }


def _get_proj_parent(layer: nn.Module, proj_name: str) -> Tuple[nn.Module, str]:
    if proj_name in ("q_proj", "k_proj", "v_proj", "o_proj"):
        return layer.self_attn, proj_name
    if proj_name in ("gate_proj", "up_proj", "down_proj"):
        return layer.mlp, proj_name
    raise ValueError(f"Unsupported projection name: {proj_name}")


def wrap_layers_with_parallel_lora(
    layers: Sequence[nn.Module],
    adapter_names: Sequence[str],
    rank: int = 16,
    alpha: float = 32.0,
    dropout: float = 0.0,
    target_projs: Sequence[str] = TARGET_PROJS,
) -> Dict[str, ParallelLoRALinear]:
    """Replace target projections across decoder layers with ParallelLoRALinear."""
    wrapped: Dict[str, ParallelLoRALinear] = {}
    for i, layer in enumerate(layers):
        for proj in target_projs:
            parent, attr = _get_proj_parent(layer, proj)
            mod = getattr(parent, attr)
            if isinstance(mod, ParallelLoRALinear):
                lora_mod = mod
            else:
                lora_mod = ParallelLoRALinear(mod, rank=rank, alpha=alpha, dropout=dropout)
                setattr(parent, attr, lora_mod)
            for name in adapter_names:
                if name not in lora_mod.lora_A:
                    lora_mod.add_adapter(name, rank=rank, alpha=alpha, activate=False)
            wrapped[f"L{i}.{proj}"] = lora_mod
    return wrapped


def unwrap_base_linear(mod: nn.Module) -> nn.Linear:
    if isinstance(mod, ParallelLoRALinear):
        return mod.base_layer
    if isinstance(mod, nn.Linear):
        return mod
    raise TypeError(f"Expected nn.Linear or ParallelLoRALinear, got {type(mod)}")


class _TwoLayerMLP(nn.Module):
    def __init__(self, in_dim: int, hid_dim: int, out_dim: int) -> None:
        super().__init__()
        self.w1 = nn.Parameter(torch.empty(hid_dim, in_dim, dtype=torch.float32))
        self.b1 = nn.Parameter(torch.zeros(hid_dim, dtype=torch.float32))
        self.w2 = nn.Parameter(torch.empty(out_dim, hid_dim, dtype=torch.float32))
        self.b2 = nn.Parameter(torch.zeros(out_dim, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.w1, a=math.sqrt(5))
        nn.init.xavier_uniform_(self.w2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.silu(F.linear(x.float(), self.w1, self.b1))
        return F.linear(h, self.w2, self.b2)


class YaverNeuralEngines(nn.Module):
    """Three built-in metacognitive neural engines (exact .yvr eng.* tensor names)."""

    def __init__(self, hidden_size: int = 2048, feature_dim: int = FEATURE_DIM) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.feature_dim = int(feature_dim)
        self.in_dim = self.hidden_size + self.feature_dim

        self.router = _TwoLayerMLP(self.in_dim, 128, 10)
        self.loop = _TwoLayerMLP(self.in_dim, 64, 1)
        self.telemetry = _TwoLayerMLP(self.in_dim, 64, 4)

    def forward(
        self, pooled_hidden: torch.Tensor, features: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        x = torch.cat([pooled_hidden.float(), features.float()], dim=-1)
        router_logits = self.router(x)
        loop_logit = self.loop(x)
        telemetry_out = self.telemetry(x)
        return {
            "router_logits": router_logits,
            "lora_weights": torch.softmax(router_logits[..., :4], dim=-1),
            "plugin_probs": torch.sigmoid(router_logits[..., 4:]),
            "loop_logit": loop_logit,
            "loop_prob": torch.sigmoid(loop_logit),
            "telemetry": telemetry_out,
        }

    def state_dict_yvr(self) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        for eng_name, mod in (("router", self.router), ("loop", self.loop), ("telemetry", self.telemetry)):
            out[f"eng.{eng_name}.w1"] = mod.w1.detach().float().cpu().contiguous()
            out[f"eng.{eng_name}.b1"] = mod.b1.detach().float().cpu().contiguous()
            out[f"eng.{eng_name}.w2"] = mod.w2.detach().float().cpu().contiguous()
            out[f"eng.{eng_name}.b2"] = mod.b2.detach().float().cpu().contiguous()
        return out

    def load_state_dict_yvr(self, sd: Dict[str, torch.Tensor]) -> None:
        with torch.no_grad():
            for eng_name, mod in (("router", self.router), ("loop", self.loop), ("telemetry", self.telemetry)):
                mod.w1.copy_(sd[f"eng.{eng_name}.w1"].to(mod.w1.device, dtype=torch.float32))
                mod.b1.copy_(sd[f"eng.{eng_name}.b1"].to(mod.b1.device, dtype=torch.float32))
                mod.w2.copy_(sd[f"eng.{eng_name}.w2"].to(mod.w2.device, dtype=torch.float32))
                mod.b2.copy_(sd[f"eng.{eng_name}.b2"].to(mod.b2.device, dtype=torch.float32))


# ---------------------------------------------------------------------------
# Compact SmolLM3-compatible dummy backbone for CPU smoke-testing & unit tests
# ---------------------------------------------------------------------------

def _apply_rope_pair(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    def _rot(x: torch.Tensor) -> torch.Tensor:
        x1 = x[..., : x.shape[-1] // 2]
        x2 = x[..., x.shape[-1] // 2 :]
        return torch.cat((-x2, x1), dim=-1)

    return (q * cos) + (_rot(q) * sin), (k * cos) + (_rot(k) * sin)


class _TinyAttention(nn.Module):
    def __init__(self, hidden_size: int, n_heads: int, n_kv_heads: int, use_rope: bool, rope_theta: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.head_dim = hidden_size // n_heads
        self.use_rope = use_rope
        self.rope_theta = rope_theta

        self.q_proj = nn.Linear(hidden_size, n_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(hidden_size, n_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(n_heads * self.head_dim, hidden_size, bias=False)

    def _rope_cos_sin(self, seq_len: int, device: torch.device, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, device=device, dtype=torch.float32) / self.head_dim))
        pos = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(pos, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(dtype)[None, None, :, :], emb.sin().to(dtype)[None, None, :, :]

    def forward(self, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        bsz, seqlen, _ = x.shape
        q = self.q_proj(x).view(bsz, seqlen, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(x).view(bsz, seqlen, self.n_kv_heads, self.head_dim).transpose(1, 2)

        if self.use_rope:
            cos, sin = self._rope_cos_sin(seqlen, x.device, x.dtype)
            q, k = _apply_rope_pair(q, k, cos, sin)

        if self.n_kv_heads != self.n_heads:
            rep = self.n_heads // self.n_kv_heads
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(bsz, seqlen, self.hidden_size)
        return self.o_proj(out)


class _TinyMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _TinyDecoderLayer(nn.Module):
    attention_type = "full_attention"

    def __init__(
        self, hidden_size: int, intermediate_size: int, n_heads: int, n_kv_heads: int,
        use_rope: bool, rope_theta: float, eps: float,
    ) -> None:
        super().__init__()
        self.input_layernorm = YaverRMSNorm(hidden_size, eps=eps)
        self.self_attn = _TinyAttention(hidden_size, n_heads, n_kv_heads, use_rope, rope_theta)
        self.post_attention_layernorm = YaverRMSNorm(hidden_size, eps=eps)
        self.mlp = _TinyMLP(hidden_size, intermediate_size)

    def forward(self, hidden_states: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        h = hidden_states + self.self_attn(self.input_layernorm(hidden_states))
        h = h + self.mlp(self.post_attention_layernorm(h))
        return h


class _TinyConfig:
    def __init__(
        self,
        vocab_size: int = 256,
        hidden_size: int = 64,
        intermediate_size: int = 128,
        num_hidden_layers: int = 4,
        num_attention_heads: int = 4,
        num_key_value_heads: int = 2,
        rms_norm_eps: float = 1e-6,
        rope_theta: float = 5000000.0,
    ) -> None:
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.head_dim = hidden_size // num_attention_heads
        self.rms_norm_eps = rms_norm_eps
        self.rope_theta = rope_theta
        self.tie_word_embeddings = True
        self.no_rope_layers = [1 if (i % 4 != 3) else 0 for i in range(num_hidden_layers)]

    def to_dict(self) -> Dict[str, Any]:
        return dict(self.__dict__)


class _TinyBackbone(nn.Module):
    def __init__(self, cfg: _TinyConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList([
            _TinyDecoderLayer(
                cfg.hidden_size,
                cfg.intermediate_size,
                cfg.num_attention_heads,
                cfg.num_key_value_heads,
                use_rope=bool(cfg.no_rope_layers[i]),
                rope_theta=cfg.rope_theta,
                eps=cfg.rms_norm_eps,
            )
            for i in range(cfg.num_hidden_layers)
        ])
        self.norm = YaverRMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.rotary_emb = None
        self.has_sliding_layers = False


class TinySmolLM3ForCausalLM(nn.Module):
    """Minimal SmolLM3-compatible CausalLM used for CPU smoke tests (no downloads)."""

    def __init__(self, cfg: Optional[_TinyConfig] = None) -> None:
        super().__init__()
        self.config = cfg or _TinyConfig()
        self.model = _TinyBackbone(self.config)
        self.lm_head = nn.Linear(self.config.hidden_size, self.config.vocab_size, bias=False)
        self.lm_head.weight = self.model.embed_tokens.weight  # tied embeddings


class YaverLoopedModel(nn.Module):
    """Unified YAVER Looped-3B + DynamicLoRA + 3 Neural Engines wrapper."""

    def __init__(
        self,
        base_model: nn.Module,
        loop_start: int = 14,
        loop_end: int = 20,
        max_loop_steps: int = 2,
        bridge_dim: int = 256,
        feature_dim: int = FEATURE_DIM,
        gradient_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        self.base_model = base_model
        self.config = base_model.config
        self.loop_start = int(loop_start)
        self.loop_end = int(loop_end)
        self.max_loop_steps = int(max_loop_steps)
        self.gradient_checkpointing = bool(gradient_checkpointing)

        hidden_size = int(self.config.hidden_size)
        eps = float(getattr(self.config, "rms_norm_eps", 1e-6))

        self.loop_core = LoopedRecurrentCore(
            hidden_size=hidden_size,
            bridge_dim=bridge_dim,
            loop_start=loop_start,
            loop_end=loop_end,
            max_loop_steps=max_loop_steps,
            rms_norm_eps=eps,
        )
        self.engines = YaverNeuralEngines(hidden_size=hidden_size, feature_dim=feature_dim)

    def _prepare_hf_inputs(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: Optional[torch.Tensor],
        position_ids: Optional[torch.Tensor],
        past_key_values: Any,
    ) -> Tuple[Optional[Dict[str, Any]], torch.Tensor, torch.Tensor, Any]:
        backbone = self.base_model.model
        past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
        cache_position = torch.arange(
            past_seen, past_seen + inputs_embeds.shape[1], device=inputs_embeds.device
        )
        if position_ids is None:
            position_ids = cache_position.unsqueeze(0)

        if getattr(backbone, "rotary_emb", None) is None:
            return None, position_ids, cache_position, None

        # Real HuggingFace SmolLM3Model path (compatible with both transformers 4.x and 5.x)
        import inspect
        from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask

        sig_params = inspect.signature(create_causal_mask).parameters
        mask_kwargs: Dict[str, Any] = {
            "config": self.config,
            "attention_mask": attention_mask,
            "position_ids": position_ids,
        }
        if "inputs_embeds" in sig_params:
            mask_kwargs["inputs_embeds"] = inputs_embeds
        else:
            mask_kwargs["input_embeds"] = inputs_embeds
        if "cache" in sig_params:
            mask_kwargs["cache"] = past_key_values
        elif "past_key_values" in sig_params:
            mask_kwargs["past_key_values"] = past_key_values
        if "cache_position" in sig_params:
            mask_kwargs["cache_position"] = cache_position
        causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
        if getattr(backbone, "has_sliding_layers", False):
            causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)
        position_embeddings = backbone.rotary_emb(inputs_embeds, position_ids)
        return causal_mask_mapping, position_ids, cache_position, position_embeddings

    def forward_hidden(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.Tensor] = None,
        loop_steps: int = 2,
        past_key_values: Any = None,
        past_key_values_loop: Optional[Tuple[Any, Any]] = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        backbone = self.base_model.model
        layers = backbone.layers
        inputs_embeds = backbone.embed_tokens(input_ids)

        causal_mask_mapping, pos_ids, cache_pos, pos_emb = self._prepare_hf_inputs(
            inputs_embeds, attention_mask, position_ids, past_key_values
        )

        def call_layer(layer: nn.Module, h: torch.Tensor, kv: Any) -> torch.Tensor:
            if causal_mask_mapping is None:
                out = layer(h)
            else:
                attn_type = getattr(layer, "attention_type", "full_attention")
                out = layer(
                    h,
                    attention_mask=causal_mask_mapping[attn_type],
                    position_ids=pos_ids,
                    past_key_values=kv,
                    use_cache=use_cache and (kv is not None),
                    cache_position=cache_pos,
                    position_embeddings=pos_emb,
                )
            return out[0] if isinstance(out, tuple) else out

        h = inputs_embeds
        use_ckpt = self.gradient_checkpointing and self.training and torch.is_grad_enabled()

        # Pre-loop layers: 0 .. loop_start - 1
        for layer in layers[: self.loop_start]:
            if use_ckpt:
                h = grad_checkpoint(lambda x, l=layer: call_layer(l, x, past_key_values), h, use_reentrant=False)
            else:
                h = call_layer(layer, h, past_key_values)

        # Looped Recurrent Core: loop_start .. loop_end - 1 with isolated KV slots
        kv0, kv1 = past_key_values_loop if past_key_values_loop is not None else (None, None)
        h = self.loop_core(
            h,
            layers[self.loop_start : self.loop_end],
            call_layer,
            loop_steps=loop_steps,
            past_key_values_0=kv0,
            past_key_values_1=kv1,
            use_grad_ckpt=use_ckpt,
        )

        # Post-loop layers: loop_end .. num_layers - 1
        for layer in layers[self.loop_end :]:
            if use_ckpt:
                h = grad_checkpoint(lambda x, l=layer: call_layer(l, x, past_key_values), h, use_reentrant=False)
            else:
                h = call_layer(layer, h, past_key_values)

        return backbone.norm(h)

    @staticmethod
    def pool_hidden(hidden_states: torch.Tensor, attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if attention_mask is None:
            return hidden_states.mean(dim=1)
        mask = attention_mask.to(hidden_states.dtype).unsqueeze(-1)
        denom = mask.sum(dim=1).clamp_min(1.0)
        return (hidden_states * mask).sum(dim=1) / denom

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        loop_steps: Optional[int] = None,
        telemetry_features: Optional[torch.Tensor] = None,
        return_hidden: bool = False,
    ) -> Dict[str, Any]:
        t = self.max_loop_steps if loop_steps is None else int(loop_steps)
        hidden = self.forward_hidden(input_ids, attention_mask=attention_mask, loop_steps=t)
        logits = self.base_model.lm_head(hidden)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].float().contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        out: Dict[str, Any] = {"logits": logits, "loss": loss, "loop_steps": t}
        if return_hidden:
            out["hidden_states"] = hidden
        if telemetry_features is not None:
            pooled = self.pool_hidden(hidden, attention_mask)
            out["engines"] = self.engines(pooled, telemetry_features)
        return out

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 32,
        temperature: float = 0.0,
        eos_token_id: Optional[int] = 128012,
        loop_steps: int = 2,
    ) -> torch.Tensor:
        self.eval()
        cur = input_ids.clone()
        for _ in range(max_new_tokens):
            out = self.forward(cur, loop_steps=loop_steps)
            next_logits = out["logits"][:, -1, :].float()
            if temperature <= 0.0:
                next_id = next_logits.argmax(dim=-1, keepdim=True)
            else:
                probs = F.softmax(next_logits / temperature, dim=-1)
                next_id = torch.multinomial(probs, num_samples=1)
            cur = torch.cat([cur, next_id], dim=-1)
            if eos_token_id is not None and (next_id == eos_token_id).all():
                break
        return cur

    def save_yaver_components(self, out_dir: Path) -> None:
        from safetensors.torch import save_file

        out_dir.mkdir(parents=True, exist_ok=True)
        save_file(self.loop_core.state_dict_yvr(), str(out_dir / "loop_core.safetensors"))
        save_file(self.engines.state_dict_yvr(), str(out_dir / "neural_engines.safetensors"))

    @classmethod
    def from_pretrained_bundle(
        cls,
        base_model_name_or_path: str,
        bundle_dir: Path,
        dtype: torch.dtype = torch.bfloat16,
        device_map: Optional[str] = "auto",
    ) -> "YaverLoopedModel":
        """Load SmolLM3 base + YAVER loop core + neural engines from a release bundle."""
        from safetensors.torch import load_file
        from transformers import AutoModelForCausalLM

        cfg_path = bundle_dir / "config.json"
        meta = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
        base = AutoModelForCausalLM.from_pretrained(
            base_model_name_or_path, torch_dtype=dtype, device_map=device_map
        )
        model = cls(
            base,
            loop_start=int(meta.get("loop_start_layer", 14)),
            loop_end=int(meta.get("loop_end_layer", 20)),
            max_loop_steps=int(meta.get("max_loop_steps", 2)),
            bridge_dim=int(meta.get("loop_bridge_dim", 256)),
        )
        loop_file = bundle_dir / "loop_core.safetensors"
        eng_file = bundle_dir / "neural_engines.safetensors"
        if loop_file.exists():
            model.loop_core.load_state_dict_yvr(load_file(str(loop_file)))
        if eng_file.exists():
            model.engines.load_state_dict_yvr(load_file(str(eng_file)))
        return model
