"""Waveform decoder: the Oobleck autoencoder's decoder half.

A stack of transposed convolutions lifts 64-channel latents at 25 Hz to 48 kHz
stereo, a factor of 1920 in five stages (10, 6, 4, 4, 2).  Each stage upsamples
once and then refines through three dilated residual units, all using the
Snake-beta activation, whose learned periodicity is what lets a convolutional
decoder produce clean sustained tones.

Only the decoder is implemented.  Encoding audio is a different job with a
different set of dependencies, and inference never needs it.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path

import torch
from torch import nn


class SnakeBeta(nn.Module):
    """``x + sin(alpha * x)^2 / beta``, with both parameters learned per channel.

    Stored in log space, which keeps them positive without a constraint and is
    how the published weights are parameterized.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        alpha = self.alpha.exp().unsqueeze(0).unsqueeze(-1)
        beta = self.beta.exp().unsqueeze(0).unsqueeze(-1)
        return x + (1.0 / (beta + 1e-9)) * torch.sin(x * alpha).pow(2)


class ResidualUnit(nn.Module):
    """Dilated conv pair around a residual connection."""

    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(channels),
            nn.Conv1d(channels, channels, 7, dilation=dilation, padding=3 * dilation),
            SnakeBeta(channels),
            nn.Conv1d(channels, channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.layers(x)


class DecoderBlock(nn.Module):
    """One upsampling stage: transposed conv, then three dilated residual units.

    The kernel is twice the stride with half-stride padding, which makes the
    output length exactly ``stride`` times the input for every even stride used
    here -- no trimming, no off-by-one accumulating across five stages.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int) -> None:
        super().__init__()
        self.layers = nn.Sequential(
            SnakeBeta(in_channels),
            nn.ConvTranspose1d(
                in_channels,
                out_channels,
                kernel_size=2 * stride,
                stride=stride,
                padding=math.ceil(stride / 2),
            ),
            ResidualUnit(out_channels, dilation=1),
            ResidualUnit(out_channels, dilation=3),
            ResidualUnit(out_channels, dilation=9),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class OobleckDecoder(nn.Module):
    """Latents ``[B, latent_dim, T]`` to audio ``[B, out_channels, T * prod(strides)]``."""

    def __init__(
        self,
        *,
        out_channels: int = 2,
        channels: int = 128,
        latent_dim: int = 64,
        c_mults: Sequence[int] = (1, 2, 4, 8, 16),
        strides: Sequence[int] = (2, 4, 4, 6, 10),
        final_tanh: bool = False,
    ) -> None:
        super().__init__()
        if len(c_mults) != len(strides):
            raise ValueError("c_mults and strides must have the same length")
        self.upsample_ratio = math.prod(strides)

        widths = [multiplier * channels for multiplier in c_mults]
        layers: list[nn.Module] = [nn.Conv1d(latent_dim, widths[-1], 7, padding=3)]
        for index in reversed(range(len(strides))):
            layers.append(
                DecoderBlock(
                    widths[index],
                    widths[index - 1] if index > 0 else channels,
                    strides[index],
                )
            )
        layers.append(SnakeBeta(channels))
        layers.append(nn.Conv1d(channels, out_channels, 7, padding=3, bias=False))
        if final_tanh:
            layers.append(nn.Tanh())
        self.layers = nn.Sequential(*layers)

    def forward(self, latents: torch.Tensor) -> torch.Tensor:
        return self.layers(latents)

    @classmethod
    def from_config(cls, config: dict) -> OobleckDecoder:
        """Build from the autoencoder config the weights were trained with.

        Only the decoder half of the config is read; ``bottleneck`` needs no
        parameters on the decode side, because a VAE bottleneck passes latents
        through unchanged.
        """
        model = config.get("model", config)
        decoder = model.get("decoder", {})
        if decoder.get("type", "oobleck") != "oobleck":
            raise ValueError(f"unsupported decoder type {decoder.get('type')!r}")
        settings = dict(decoder.get("config", {}))
        if not settings.get("use_snake", True):
            raise ValueError("only the Snake-beta variant of this decoder is implemented")
        return cls(
            out_channels=settings.get("out_channels", 2),
            channels=settings.get("channels", 128),
            latent_dim=settings.get("latent_dim", model.get("latent_dim", 64)),
            c_mults=settings.get("c_mults", (1, 2, 4, 8, 16)),
            strides=settings.get("strides", (2, 4, 4, 6, 10)),
            final_tanh=settings.get("final_tanh", False),
        )

    @classmethod
    def from_config_file(cls, path: str | Path) -> OobleckDecoder:
        return cls.from_config(json.loads(Path(path).read_text(encoding="utf-8")))
