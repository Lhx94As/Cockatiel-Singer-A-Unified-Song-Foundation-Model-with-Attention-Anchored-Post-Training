"""The interface between the language model and any waveform decoder.

The language model's entire output is a sequence of integers in
``[0, 32768)`` at 25 Hz.  Anything that can turn those into audio is a valid
decoder, which keeps the model side of this repository independent of the
codec implementation you have available.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence

import torch


class CodecDecoder(ABC):
    """Turn semantic codes into a waveform.

    Implementations return a float tensor shaped ``[channels, samples]`` at
    :attr:`sample_rate`, with one code worth of audio per input code and no
    normalization, fades or silence trimming applied.
    """

    sample_rate: int = 48000
    channels: int = 2

    @abstractmethod
    def decode(self, codes: Sequence[int]) -> torch.Tensor:
        """Decode one sequence of codes to ``[channels, samples]``."""

    def decode_batch(self, batches: Sequence[Sequence[int]]) -> list[torch.Tensor]:
        """Decode several sequences.  Override when the backend can batch."""
        return [self.decode(codes) for codes in batches]

    def close(self) -> None:  # noqa: B027 -- optional hook, not every backend holds resources
        """Release accelerator memory.  Safe to call more than once."""

    def __enter__(self) -> CodecDecoder:
        return self

    def __exit__(self, *exception) -> None:
        self.close()


class CodecUnavailable(RuntimeError):
    """Raised when a codec backend's code or weights are not installed."""
