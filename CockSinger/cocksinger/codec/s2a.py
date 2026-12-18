"""Semantic-to-acoustic refinement.

The codes carry what is sung and played; they carry much less about how it
sounds.  This small causal transformer predicts the acoustic detail that the
semantic embedding leaves out, and its output is added back as a residual, so
the diffusion model is conditioned on semantics *plus* a predicted timbre.

Four layers, 1024 wide, grouped-query attention with rotary positions.  The one
structural oddity is that normalization sits **after** each sublayer and inside
the residual branch rather than before it; that is how the published weights
were trained, and moving it changes the output.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class S2AConfig:
    """Geometry of the semantic-to-acoustic decoder."""

    hidden_size: int = 1024
    num_layers: int = 4
    num_attention_heads: int = 16
    num_key_value_heads: int = 8
    intermediate_size: int = 2816
    rope_theta: float = 10000.0
    rms_norm_eps: float = 1e-6
    with_residual: bool = True

    @property
    def head_dim(self) -> int:
        if self.hidden_size % self.num_attention_heads:
            raise ValueError("hidden_size must be divisible by num_attention_heads")
        return self.hidden_size // self.num_attention_heads


class RMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        dtype = hidden_states.dtype
        hidden_states = hidden_states.float()
        variance = hidden_states.pow(2).mean(-1, keepdim=True)
        hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * hidden_states.to(dtype)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x[..., : x.shape[-1] // 2], x[..., x.shape[-1] // 2 :]
    return torch.cat((-second, first), dim=-1)


class RotaryEmbedding(nn.Module):
    """Rotary positions, computed per call from explicit position ids."""

    def __init__(self, dim: int, base: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.int64).float() / dim))
        # Persistent so the parameter set matches the published checkpoint exactly.
        self.register_buffer("inv_freq", inv_freq, persistent=True)

    @torch.no_grad()
    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        inv_freq = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1)
        positions = position_ids[:, None, :].float()
        # Angles are always computed in float32: at 16-bit the phase drifts
        # audibly over a 1000-frame window.
        with torch.autocast(device_type=x.device.type, enabled=False):
            frequencies = (inv_freq @ positions).transpose(1, 2)
            emb = torch.cat((frequencies, frequencies), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos, sin, dim: int = 2):
    cos, sin = cos.unsqueeze(dim), sin.unsqueeze(dim)
    return (q * cos) + (rotate_half(q) * sin), (k * cos) + (rotate_half(k) * sin)


class Attention(nn.Module):
    """Causal grouped-query self-attention."""

    def __init__(self, config: S2AConfig) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.groups = self.num_heads // self.num_key_value_heads

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.rotary_emb = RotaryEmbedding(self.head_dim, base=config.rope_theta)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        batch, length, _ = hidden_states.shape
        query = self.q_proj(hidden_states).view(batch, length, self.num_heads, self.head_dim)
        key = self.k_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)
        value = self.v_proj(hidden_states).view(batch, length, self.num_key_value_heads, self.head_dim)

        cos, sin = self.rotary_emb(value, position_ids)
        query, key = apply_rotary_pos_emb(query, key, cos, sin)

        query = query.transpose(1, 2)
        key = key.transpose(1, 2).repeat_interleave(self.groups, dim=1)
        value = value.transpose(1, 2).repeat_interleave(self.groups, dim=1)

        attention = F.scaled_dot_product_attention(query, key, value, is_causal=True)
        attention = attention.transpose(1, 2).reshape(batch, length, -1)
        return self.o_proj(attention)


class MLP(nn.Module):
    def __init__(self, config: S2AConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.gelu(self.gate_proj(x)) * self.up_proj(x))


class DecoderLayer(nn.Module):
    """Attention and MLP sublayers, each normalized after the fact."""

    def __init__(self, config: S2AConfig) -> None:
        super().__init__()
        self.self_attn = Attention(config)
        self.mlp = MLP(config)
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor, position_ids: torch.Tensor) -> torch.Tensor:
        hidden_states = hidden_states + self.input_layernorm(
            self.self_attn(hidden_states, position_ids)
        )
        return hidden_states + self.post_attention_layernorm(self.mlp(hidden_states))


class S2ADecoder(nn.Module):
    """Predict acoustic detail from a semantic embedding, ``[B, dim, T]`` both ways."""

    def __init__(self, config: S2AConfig | None = None) -> None:
        super().__init__()
        self.config = config or S2AConfig()
        self.decoder_layers = nn.ModuleList(
            [DecoderLayer(self.config) for _ in range(self.config.num_layers)]
        )

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        hidden_states = embedding.transpose(1, 2)
        position_ids = torch.arange(
            hidden_states.shape[1], device=hidden_states.device
        ).unsqueeze(0)
        for layer in self.decoder_layers:
            hidden_states = layer(hidden_states, position_ids)
        return hidden_states.transpose(1, 2)

    def refine(self, embedding: torch.Tensor) -> torch.Tensor:
        """Apply the prediction the way the diffusion model expects it."""
        predicted = self(embedding)
        return embedding + predicted if self.config.with_residual else predicted
