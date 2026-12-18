"""Conversion and validation between sampled token IDs and codec codes.

The language model emits vocabulary IDs; the codec consumes codebook indices in
``[0, 32768)``.  The mapping is a constant offset, but it is worth keeping in
one place because an off-by-one here decodes to plausible-sounding noise rather
than to an error.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence

from .constants import (
    CODE_END_ID,
    CODE_START_ID,
    CODEBOOK_SIZE,
    MUSIC_EOS_ID,
)


class CompletionError(ValueError):
    """Raised when a completion contains something the codec cannot accept."""


def token_to_code(token_id: int) -> int:
    if not CODE_START_ID <= token_id <= CODE_END_ID:
        raise CompletionError(f"token {token_id} is not a semantic code")
    return token_id - CODE_START_ID


def code_to_token(code: int) -> int:
    if not 0 <= code < CODEBOOK_SIZE:
        raise CompletionError(f"code {code} is outside the codebook")
    return code + CODE_START_ID


def completion_to_codes(token_ids: Sequence[int]) -> tuple[list[int], bool]:
    """Strip a trailing music EOS and convert the rest to codebook indices.

    Returns the codes and whether the model actually stopped on its own EOS
    rather than running into the context limit.  An EOS anywhere but at the end
    means the sequence was assembled incorrectly, so it is rejected instead of
    being silently truncated.
    """
    token_ids = list(token_ids)
    if not token_ids:
        raise CompletionError("empty completion")
    ended = token_ids[-1] == MUSIC_EOS_ID
    body = token_ids[:-1] if ended else token_ids
    if MUSIC_EOS_ID in body:
        raise CompletionError("music EOS appears before the end of the completion")
    if not body:
        raise CompletionError("completion contains no music codes")
    return [token_to_code(t) for t in body], ended


def validate_codes(codes: Iterable[int], *, max_codes: int = 16384) -> list[int]:
    """Check a code sequence before handing it to the codec."""
    codes = list(codes)
    if not codes:
        raise CompletionError("empty code sequence")
    if len(codes) > max_codes:
        raise CompletionError(f"{len(codes)} codes exceeds the {max_codes} limit")
    if any(not isinstance(c, int) or not 0 <= c < CODEBOOK_SIZE for c in codes):
        raise CompletionError("codes must be integers in [0, 32768)")
    return codes


def check_paired_completions(
    conditional: Sequence[int], unconditional: Sequence[int]
) -> None:
    """Assert that both CFG branches followed the same sampled trajectory.

    Only one token is sampled per step and it is appended to both branches, so
    any divergence means the branches desynchronized and the guidance applied
    to later steps was computed from mismatched histories.
    """
    if list(conditional) != list(unconditional):
        raise CompletionError("conditional and unconditional histories diverged")
