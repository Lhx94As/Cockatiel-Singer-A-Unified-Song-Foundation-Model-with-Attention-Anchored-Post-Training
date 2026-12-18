"""Classifier-free guidance and sampling over the legal music vocabulary.

Only 32769 of the 184448 vocabulary entries may ever be sampled: the music EOS
and the 32768 semantic codes.  Rather than masking the full row, these helpers
work on a compact *candidate* layout::

    index 0            -> music EOS
    index 1 .. 32768   -> codes 0 .. 32767

which keeps the guidance arithmetic and the sampler cheap and makes the
"nothing else is reachable" property structural instead of a runtime check.
"""

from __future__ import annotations

import torch

from .constants import CODE_END_ID, CODE_START_ID, CODEBOOK_SIZE, MUSIC_EOS_ID

CANDIDATE_COUNT = CODEBOOK_SIZE + 1
EOS_CANDIDATE = 0


def gather_candidates(logits: torch.Tensor, *, allow_eos: bool = True) -> torch.Tensor:
    """Slice the two legal vocabulary ranges out of full-vocabulary logits.

    ``logits`` is ``[..., vocab]``.  Both ranges are contiguous, so this is two
    views and one concatenation rather than a 184K-wide mask.
    """
    if logits.shape[-1] <= CODE_END_ID:
        raise ValueError(
            f"logits have {logits.shape[-1]} columns, too few for this vocabulary"
        )
    codes = logits[..., CODE_START_ID : CODE_END_ID + 1]
    if not allow_eos:
        return codes
    eos = logits[..., MUSIC_EOS_ID : MUSIC_EOS_ID + 1]
    return torch.cat([eos, codes], dim=-1)


def candidate_to_token(index: torch.Tensor | int) -> torch.Tensor | int:
    """Map a candidate index back to a vocabulary ID."""
    if isinstance(index, int):
        return MUSIC_EOS_ID if index == EOS_CANDIDATE else CODE_START_ID + index - 1
    return torch.where(
        index == EOS_CANDIDATE,
        torch.full_like(index, MUSIC_EOS_ID),
        index + (CODE_START_ID - 1),
    )


def apply_cfg(
    conditional: torch.Tensor, unconditional: torch.Tensor, scale: float
) -> torch.Tensor:
    """Blend the two branches: ``uncond + scale * (cond - uncond)``.

    The blend stays in model dtype; the sampler promotes its result to float32.

    ``scale == 1`` returns the conditional branch unchanged rather than
    recomputing it, so CFG-free runs are exactly CFG-free.
    """
    if conditional.shape != unconditional.shape:
        raise ValueError("the two CFG branches have different shapes")
    if scale == 1:
        return conditional
    return unconditional + scale * (conditional - unconditional)


def filter_top_p_top_k(
    logits: torch.Tensor, *, top_p: float = 1.0, top_k: int = 0
) -> torch.Tensor:
    """Mask out everything outside the nucleus / top-k of each row."""
    if top_k and 0 < top_k < logits.shape[-1]:
        threshold = torch.topk(logits, top_k, dim=-1).values[..., -1:]
        logits = logits.masked_fill(logits < threshold, float("-inf"))
    if 0 < top_p < 1.0:
        ordered, order = torch.sort(logits, descending=True, dim=-1)
        probabilities = ordered.softmax(dim=-1)
        # Exclusive cumulative mass: keep the first entry that crosses the
        # threshold, drop everything after it.
        drop = probabilities.cumsum(dim=-1) - probabilities >= top_p
        drop[..., 0] = False
        logits = logits.masked_fill(
            torch.zeros_like(drop).scatter(-1, order, drop), float("-inf")
        )
    return logits


def sample(
    logits: torch.Tensor,
    *,
    temperature: float = 0.9,
    top_p: float = 1.0,
    top_k: int = 0,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one candidate index per row from guided logits.

    ``temperature == 0`` is greedy.  Sampling happens in float32 regardless of
    the model dtype: a bfloat16 softmax over 32769 entries loses the tail that
    makes this model's output interesting.
    """
    if not torch.isfinite(logits).all():
        raise ValueError("Cannot sample nonfinite music logits")
    logits = logits.float()
    if temperature <= 0:
        return logits.argmax(dim=-1)
    logits = filter_top_p_top_k(logits / temperature, top_p=top_p, top_k=top_k)
    probabilities = logits.softmax(dim=-1)
    return torch.multinomial(probabilities, num_samples=1, generator=generator).squeeze(-1)
