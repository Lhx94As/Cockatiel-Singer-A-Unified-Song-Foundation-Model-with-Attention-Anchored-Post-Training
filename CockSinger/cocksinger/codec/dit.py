"""Diffusion transformer: conditioning embeddings to VAE latents.

A multimodal DiT carries two streams -- the audio latents being denoised and the
conditioning embedding -- through 32 joint-attention blocks.  Each block
concatenates the two streams along time before attending, so every latent frame
can look at every conditioning frame and vice versa, and each stream keeps its
own projections, normalization and modulation.

Sampling is rectified flow: start from Gaussian noise at ``t = 0`` and integrate
a predicted velocity field to ``t = 1`` with explicit Euler steps.  Guidance
compares the conditioned velocity against an unconditioned one obtained by
zeroing the conditioning, the same construction the language model uses on its
own side.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from torch import nn


@dataclass(frozen=True)
class DiTConfig:
    """Geometry of the diffusion transformer."""

    in_channels_x: int = 64  # VAE latent channels
    in_channels_c: int = 1024  # conditioning embedding channels
    dim_x: int = 1024
    dim_c: int = 1024
    dim_y: int = 768  # modulation width
    depth: int = 32
    num_heads: int = 16
    seq_len: int = 1000
    global_cond_dim: int = 1024
    mlp_ratio: float = 4.0
    qk_norm: bool = True
    norm_feat: bool = True

    @classmethod
    def from_mapping(cls, values: dict) -> DiTConfig:
        """Read the fields we use out of a training config, ignoring the rest."""
        known = {field for field in cls.__dataclass_fields__}
        return cls(**{k: v for k, v in values.items() if k in known})


class LatentNormalizer(nn.Module):
    """Whitens VAE latents into the space the flow was trained in.

    Channel means and variances were accumulated during training and stored as
    running sums.  Sampling starts from standard Gaussian noise, so getting this
    wrong does not fail loudly -- it just shifts the whole output distribution.
    """

    def __init__(self, dim: int = 64) -> None:
        super().__init__()
        self.register_buffer("counts", torch.zeros(1))
        self.register_buffer("sum_x", torch.zeros(dim))
        self.register_buffer("sum_x2", torch.zeros(dim))

    @property
    def mean(self) -> torch.Tensor:
        mean = self.sum_x / self.counts.clamp(min=1)
        return torch.zeros_like(mean) if self.counts < 10 else mean

    @property
    def std(self) -> torch.Tensor:
        variance = (self.sum_x2 / self.counts.clamp(min=1) - self.mean**2).clamp(min=0)
        std = variance.sqrt()
        return torch.ones_like(std) if self.counts < 10 else std

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        scale = 1.0 / self.std.clamp(min=1e-12)
        return (x - self.mean.view(1, -1, 1)) * scale.view(1, -1, 1)

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std.view(1, -1, 1) + self.mean.view(1, -1, 1)


class RMSNorm(nn.Module):
    """Per-head query/key normalization, applied over the head dimension."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.scale


class RotaryEmbedding(nn.Module):
    """Rotary positions with a cached table, shaped for ``[B, H, T, D]`` tensors."""

    def __init__(self, dim: int, max_seq_len: int = 2000, theta: float = 10000.0) -> None:
        super().__init__()
        inv_freq = 1.0 / (theta ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
        self.register_buffer("inv_freq", inv_freq, persistent=True)
        self.max_seq_len = 0
        self._build_cache(max_seq_len)

    def _build_cache(self, seq_len: int) -> None:
        self.max_seq_len = seq_len
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        emb = torch.cat([torch.outer(t, self.inv_freq)] * 2, dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None], persistent=False)

    def forward(self, x: torch.Tensor, seq_len: int):
        if seq_len > self.max_seq_len:
            self._build_cache(seq_len)
        return (
            self.cos_cached[:, :, :seq_len].to(x.dtype),
            self.sin_cached[:, :, :seq_len].to(x.dtype),
        )


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return torch.cat((-second, first), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor, cos, sin):
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class TimestepEmbedder(nn.Module):
    """Sinusoidal timestep features, projected to the modulation width."""

    def __init__(self, hidden_size: int, frequency_size: int = 256) -> None:
        super().__init__()
        self.frequency_size = frequency_size
        self.mlp = nn.Sequential(
            nn.Linear(frequency_size, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )

    @staticmethod
    def frequencies(t: torch.Tensor, dim: int, max_period: float = 10000.0) -> torch.Tensor:
        half = dim // 2
        scales = torch.exp(
            -math.log(max_period) * torch.arange(half, dtype=torch.float32) / half
        ).to(t.device)
        args = t[:, None].float() * scales[None]
        embedding = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
        if dim % 2:
            embedding = torch.cat([embedding, torch.zeros_like(embedding[:, :1])], dim=-1)
        return embedding

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.frequencies(t, self.frequency_size).to(self.mlp[0].weight.dtype))


class JointAttention(nn.Module):
    """Attention over the two streams concatenated along time.

    Both streams share one attention operation but keep separate projections, so
    the audio stream can attend to conditioning frames and the conditioning
    stream is itself refined by what the audio is doing.
    """

    def __init__(self, dim_x: int, dim_c: int, num_heads: int, qk_norm: bool = True) -> None:
        super().__init__()
        if dim_x % num_heads or dim_c % num_heads:
            raise ValueError("both stream widths must be divisible by num_heads")
        if dim_x // num_heads != dim_c // num_heads:
            raise ValueError("streams must share a head dimension to be concatenated")
        self.num_heads = num_heads
        self.head_dim = dim_x // num_heads
        self.qk_norm = qk_norm

        self.qkv_x = nn.Linear(dim_x, dim_x * 3)
        self.qkv_c = nn.Linear(dim_c, dim_c * 3)
        if qk_norm:
            self.q_norm_x = RMSNorm(self.head_dim)
            self.k_norm_x = RMSNorm(self.head_dim)
            self.q_norm_c = RMSNorm(self.head_dim)
            self.k_norm_c = RMSNorm(self.head_dim)
        self.proj_x = nn.Linear(dim_x, dim_x)
        self.proj_c = nn.Linear(dim_c, dim_c)

    def forward(self, x: torch.Tensor, c: torch.Tensor, rope_x=None, rope_c=None):
        batch, length_x, width = x.shape
        length_c = c.shape[1]

        qkv_x = self.qkv_x(x).reshape(batch, length_x, 3, self.num_heads, self.head_dim)
        qkv_c = self.qkv_c(c).reshape(batch, length_c, 3, self.num_heads, self.head_dim)
        q_x, k_x, v_x = qkv_x.unbind(2)
        q_c, k_c, v_c = qkv_c.unbind(2)

        if self.qk_norm:
            q_x, k_x = self.q_norm_x(q_x), self.k_norm_x(k_x)
            q_c, k_c = self.q_norm_c(q_c), self.k_norm_c(k_c)

        q_x, k_x, v_x = (t.transpose(1, 2) for t in (q_x, k_x, v_x))
        q_c, k_c, v_c = (t.transpose(1, 2) for t in (q_c, k_c, v_c))
        if rope_x is not None:
            q_x, k_x = apply_rope(q_x, k_x, *rope_x)
        if rope_c is not None:
            q_c, k_c = apply_rope(q_c, k_c, *rope_c)

        attention = F.scaled_dot_product_attention(
            torch.cat([q_x, q_c], dim=2),
            torch.cat([k_x, k_c], dim=2),
            torch.cat([v_x, v_c], dim=2),
        )
        attention = attention.transpose(1, 2).reshape(batch, length_x + length_c, width)
        return self.proj_x(attention[:, :length_x]), self.proj_c(attention[:, length_x:])


class MMDiTBlock(nn.Module):
    """One joint-attention block, modulated by the timestep embedding.

    A single linear layer predicts twelve vectors from the modulation input:
    shift, scale and an output gate for the attention and MLP sublayers of each
    stream.  The gate is what lets a freshly initialized block start as identity.
    """

    def __init__(
        self,
        dim_x: int,
        dim_c: int,
        dim_y: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qk_norm: bool = True,
    ) -> None:
        super().__init__()
        self.dim_x, self.dim_c = dim_x, dim_c
        self.modulation_linear = nn.Sequential(nn.SiLU(), nn.Linear(dim_y, 6 * dim_x + 6 * dim_c))
        self.norm1_x = nn.LayerNorm(dim_x, elementwise_affine=False, eps=1e-6)
        self.norm1_c = nn.LayerNorm(dim_c, elementwise_affine=False, eps=1e-6)
        self.norm2_x = nn.LayerNorm(dim_x, elementwise_affine=False, eps=1e-6)
        self.norm2_c = nn.LayerNorm(dim_c, elementwise_affine=False, eps=1e-6)
        self.attn = JointAttention(dim_x, dim_c, num_heads, qk_norm=qk_norm)
        self.mlp_x = nn.Sequential(
            nn.Linear(dim_x, int(dim_x * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(dim_x * mlp_ratio), dim_x),
        )
        self.mlp_c = nn.Sequential(
            nn.Linear(dim_c, int(dim_c * mlp_ratio)),
            nn.GELU(approximate="tanh"),
            nn.Linear(int(dim_c * mlp_ratio), dim_c),
        )

    @staticmethod
    def _modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
        return x * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)

    def forward(self, x: torch.Tensor, c: torch.Tensor, y: torch.Tensor, rope_x=None, rope_c=None):
        params_x, params_c = torch.split(
            self.modulation_linear(y), [6 * self.dim_x, 6 * self.dim_c], dim=1
        )
        scale_x, shift_x, gate_x, mlp_scale_x, mlp_shift_x, mlp_gate_x = params_x.chunk(6, dim=1)
        scale_c, shift_c, gate_c, mlp_scale_c, mlp_shift_c, mlp_gate_c = params_c.chunk(6, dim=1)

        attn_x, attn_c = self.attn(
            self._modulate(self.norm1_x(x), shift_x, scale_x),
            self._modulate(self.norm1_c(c), shift_c, scale_c),
            rope_x,
            rope_c,
        )
        x = x + attn_x * gate_x.unsqueeze(1)
        c = c + attn_c * gate_c.unsqueeze(1)

        x = x + self.mlp_x(self._modulate(self.norm2_x(x), mlp_shift_x, mlp_scale_x)) * mlp_gate_x.unsqueeze(1)
        c = c + self.mlp_c(self._modulate(self.norm2_c(c), mlp_shift_c, mlp_scale_c)) * mlp_gate_c.unsqueeze(1)
        return x, c


class MMDiTBackbone(nn.Module):
    """Predicts a velocity field for the audio latents."""

    def __init__(self, config: DiTConfig) -> None:
        super().__init__()
        self.config = config
        self.in_channels_x = config.in_channels_x
        self.x_proj = nn.Linear(config.in_channels_x, config.dim_x)
        self.c_proj = nn.Linear(config.in_channels_c, config.dim_c)
        self.rope = RotaryEmbedding(config.dim_x // config.num_heads, max_seq_len=config.seq_len + 1000)
        self.t_embedder = TimestepEmbedder(config.dim_y)
        if config.global_cond_dim > 0:
            self.global_proj = nn.Linear(config.global_cond_dim, config.dim_y)
        self.y_embedder = nn.Sequential(
            nn.Linear(config.dim_y, config.dim_y),
            nn.SiLU(),
            nn.Linear(config.dim_y, config.dim_y),
        )
        self.blocks = nn.ModuleList(
            [
                MMDiTBlock(
                    config.dim_x,
                    config.dim_c,
                    config.dim_y,
                    config.num_heads,
                    mlp_ratio=config.mlp_ratio,
                    qk_norm=config.qk_norm,
                )
                for _ in range(config.depth)
            ]
        )
        self.final_norm = nn.LayerNorm(config.dim_x, elementwise_affine=False, eps=1e-6)
        self.final_linear = nn.Linear(config.dim_x, config.in_channels_x)
        self.final_mod_linear = nn.Linear(config.dim_y, 2 * config.dim_x)

    def forward(
        self,
        x: torch.Tensor,
        c: torch.Tensor,
        timestep: torch.Tensor,
        global_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = self.x_proj(x.permute(0, 2, 1))
        c = self.c_proj(c.permute(0, 2, 1))
        rope_x = self.rope(x, x.shape[1])
        rope_c = self.rope(c, c.shape[1])

        y = self.t_embedder(timestep)
        if self.config.global_cond_dim > 0 and global_cond is not None:
            y = y + self.global_proj(global_cond)
        y = self.y_embedder(y)

        for block in self.blocks:
            x, c = block(x, c, y, rope_x, rope_c)

        shift, scale = self.final_mod_linear(y).chunk(2, dim=1)
        x = self.final_norm(x) * (1 + scale.unsqueeze(1)) + shift.unsqueeze(1)
        return self.final_linear(x).permute(0, 2, 1)


class FlowMatchingDiT(nn.Module):
    """The backbone plus the sampler and latent normalization around it."""

    sigma_min = 1e-4

    def __init__(self, config: DiTConfig | None = None) -> None:
        super().__init__()
        self.config = config or DiTConfig()
        self.model = MMDiTBackbone(self.config)
        self.normfeat = LatentNormalizer(self.config.in_channels_x) if self.config.norm_feat else None

    @staticmethod
    def schedule(steps: int, rho: float, device, dtype) -> torch.Tensor:
        """Time points from 0 to 1, optionally bunched toward the end.

        ``rho > 1`` spends more steps near ``t = 1``, where the fine detail is
        resolved; ``rho < 1`` spends them near ``t = 0``, on overall structure.
        """
        linear = torch.linspace(0, 1, steps + 1, device=device, dtype=dtype)
        return 1.0 - torch.pow(1.0 - linear, rho)

    @torch.no_grad()
    def sample(
        self,
        conditioning: torch.Tensor,
        *,
        steps: int = 50,
        cfg_scale: float = 1.5,
        rho: float = 1.0,
        context_latents: torch.Tensor | None = None,
        context_length: int = 0,
        generator: torch.Generator | None = None,
        progress: bool = False,
    ) -> torch.Tensor:
        """Integrate the flow from noise to latents, conditioned on ``[B, C, T]``.

        ``context_latents`` pins the first ``context_length`` frames to a known
        prefix.  It is re-imposed at every step rather than only at the start:
        the model would otherwise drift away from it, and the whole point of the
        prefix is that the next window continues the previous one seamlessly.
        """
        if steps < 1:
            raise ValueError("steps must be at least 1")
        batch, _, length = conditioning.shape
        device, dtype = conditioning.device, conditioning.dtype

        shape = (batch, self.config.in_channels_x, length)
        if generator is not None and generator.device.type != device.type:
            # A CPU generator cannot fill a device tensor; draw then move, which
            # also makes a seeded decode reproducible across accelerators.
            noise = torch.randn(shape, generator=generator, dtype=torch.float32).to(device, dtype)
        else:
            noise = torch.randn(shape, device=device, dtype=dtype, generator=generator)
        x = noise.clone()
        if context_latents is not None and context_length > 0:
            if self.normfeat is not None:
                context_latents = self.normfeat.normalize(context_latents)
            context_latents = context_latents.to(device=device, dtype=dtype)

        pooled = conditioning.mean(dim=2)
        guided = cfg_scale > 1.0
        if guided:
            # The unconditional branch is literally the absence of conditioning.
            conditioning_in = torch.cat([conditioning, torch.zeros_like(conditioning)], dim=0)
            pooled_in = torch.cat([pooled, torch.zeros_like(pooled)], dim=0)
        else:
            conditioning_in, pooled_in = conditioning, pooled

        times = self.schedule(steps, rho, device, dtype)
        span = range(steps)
        if progress:
            from tqdm.auto import tqdm

            span = tqdm(span, desc=f"codec (cfg={cfg_scale}, {steps} steps)", leave=False)

        for index in span:
            t_now, t_next = times[index], times[index + 1]
            if context_latents is not None and context_length > 0:
                # Where the prefix is known, x_t is known exactly.
                x[:, :, :context_length] = (
                    (1 - (1 - self.sigma_min) * t_now) * noise[:, :, :context_length]
                    + t_now * context_latents[:, :, :context_length]
                )
            t = torch.full((batch,), float(t_now), device=device, dtype=dtype)
            if guided:
                velocity = self.model(
                    torch.cat([x, x], dim=0), conditioning_in, torch.cat([t, t], dim=0), pooled_in
                )
                conditional, unconditional = velocity.chunk(2, dim=0)
                velocity = unconditional + cfg_scale * (conditional - unconditional)
            else:
                velocity = self.model(x, conditioning_in, t, pooled_in)
            x = x + velocity * (t_next - t_now)

        if context_latents is not None and context_length > 0:
            x[:, :, :context_length] = context_latents[:, :, :context_length]
        return self.normfeat.denormalize(x) if self.normfeat is not None else x
