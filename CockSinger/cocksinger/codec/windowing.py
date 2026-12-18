"""Sliding-window plan for decoding a song longer than the decoder's window.

The diffusion decoder is trained on a fixed 40-second window (1000 codes at
25 Hz).  A full song is decoded as overlapping windows that hop three quarters
of a window at a time; each window after the first is conditioned on the tail
latents of its predecessor, and the rendered audio is crossfaded over the
overlap.

The code sequence is cyclically tiled up to a whole number of hops first.  That
padding is what the decoder sees; the caller trims the result back to the real
duration afterwards, so the tiling never lengthens the song.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class WindowPlan:
    """Where each decoder window starts, and how much padding it needs."""

    code_count: int
    window_frames: int
    hop_frames: int
    overlap_frames: int
    padded_frames: int
    starts: tuple[int, ...]

    @property
    def window_count(self) -> int:
        return len(self.starts)


def plan_windows(
    code_count: int, *, window_frames: int = 1000, overlap_divisor: int = 4
) -> WindowPlan:
    """Cover ``code_count`` codes with whole windows.

    ``overlap_divisor`` of 4 gives a 3/4 hop, i.e. a quarter-window crossfade.
    A song shorter than one window still gets exactly one window, which is why
    very short inputs must be tiled rather than decoded as a stub.
    """
    if code_count <= 0:
        raise ValueError("cannot plan windows for an empty code sequence")
    if window_frames <= 0 or overlap_divisor < 2:
        raise ValueError("invalid window geometry")
    hop = window_frames // overlap_divisor * (overlap_divisor - 1)
    overlap = window_frames - hop
    count = max(1, math.ceil((code_count - overlap) / hop))
    return WindowPlan(
        code_count=code_count,
        window_frames=window_frames,
        hop_frames=hop,
        overlap_frames=overlap,
        padded_frames=count * hop + overlap,
        starts=tuple(index * hop for index in range(count)),
    )


def tile_codes(codes: Sequence[int], length: int) -> list[int]:
    """Repeat ``codes`` cyclically to exactly ``length`` entries."""
    codes = list(codes)
    if not codes:
        raise ValueError("cannot tile an empty code sequence")
    if len(codes) >= length:
        return codes[:length]
    repeats = math.ceil(length / len(codes))
    return (codes * repeats)[:length]


def crossfade(previous, current, overlap_samples: int):
    """Linear-crossfade ``current`` onto the tail of ``previous``.

    Both are ``[channels, samples]``.  The result is the concatenation with the
    overlapping region blended, which is what keeps window boundaries from
    clicking.
    """
    import torch

    if overlap_samples <= 0 or previous.shape[-1] < overlap_samples:
        return torch.cat([previous, current], dim=-1)
    fade = torch.linspace(
        0.0, 1.0, overlap_samples, device=previous.device, dtype=previous.dtype
    ).unsqueeze(0)
    blended = previous[:, -overlap_samples:] * (1.0 - fade) + current[:, :overlap_samples] * fade
    return torch.cat([previous[:, :-overlap_samples], blended, current[:, overlap_samples:]], dim=-1)
