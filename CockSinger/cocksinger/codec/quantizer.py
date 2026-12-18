"""Semantic codes to conditioning embeddings.

The language model's output is an index into a 32768-entry codebook of
32-dimensional vectors.  Decoding that index back into something the diffusion
model can be conditioned on is a lookup followed by one linear projection into
the 1024-dimensional space the codec was trained against.

The waveform encoder and its quantizer live in :mod:`cocksinger.tokenizer`.
Decoding only needs the lookup and output projection implemented here.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from ..constants import CODEBOOK_SIZE


class SemanticCodebook(nn.Module):
    """Lookup + projection: ``[B, T]`` or ``[B, 1, T]`` codes to ``[B, dim, T]``."""

    def __init__(
        self,
        *,
        codebook_size: int = CODEBOOK_SIZE,
        codebook_dim: int = 32,
        hidden_size: int = 1024,
    ) -> None:
        super().__init__()
        self.codebook_size = codebook_size
        self.codebook_dim = codebook_dim
        self.hidden_size = hidden_size
        # Named to match the published weights: the codebook is a plain table
        # even though training updated it with an EMA rather than a gradient.
        self.embedding = nn.Parameter(torch.zeros(codebook_size, codebook_dim))
        self.proj_out = nn.Linear(codebook_dim, hidden_size, bias=False)

    def forward(self, codes: torch.Tensor) -> torch.Tensor:
        if codes.dim() == 3:
            if codes.shape[1] != 1:
                raise ValueError(
                    f"this codec has a single codebook; got {codes.shape[1]} streams"
                )
            codes = codes.squeeze(1)
        if codes.dim() != 2:
            raise ValueError(f"expected codes shaped [B, T], got {tuple(codes.shape)}")
        if codes.dtype not in (torch.int32, torch.int64):
            codes = codes.long()
        if int(codes.min()) < 0 or int(codes.max()) >= self.codebook_size:
            raise ValueError(f"codes must lie in [0, {self.codebook_size})")
        vectors = F.embedding(codes, self.embedding.to(codes.device))
        return self.proj_out(vectors).transpose(1, 2).contiguous()

    def load_tensors(self, embedding: torch.Tensor, proj_out: torch.Tensor) -> None:
        """Install the two tensors that make up this module.

        Kept explicit rather than going through ``load_state_dict`` because the
        pair is extracted out of a much larger training checkpoint, and a silent
        shape mismatch here would produce audio that sounds almost right.
        """
        if tuple(embedding.shape) != (self.codebook_size, self.codebook_dim):
            raise ValueError(
                f"codebook is {tuple(embedding.shape)}, expected "
                f"{(self.codebook_size, self.codebook_dim)}"
            )
        if tuple(proj_out.shape) != (self.hidden_size, self.codebook_dim):
            raise ValueError(
                f"projection is {tuple(proj_out.shape)}, expected "
                f"{(self.hidden_size, self.codebook_dim)}"
            )
        with torch.no_grad():
            self.embedding.copy_(embedding.float())
            self.proj_out.weight.copy_(proj_out.float())
