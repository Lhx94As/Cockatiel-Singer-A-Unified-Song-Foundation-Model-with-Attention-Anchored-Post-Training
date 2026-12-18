"""CockSinger: lyrics and style to full-length song audio.

A Qwen3-4B backbone generates a 25 Hz sequence of semantic music codes from a
text request, and a diffusion codec renders those codes as 48 kHz stereo audio.

    from cocksinger import SongPipeline, SongRequest

    pipeline = SongPipeline.from_pretrained("path/to/checkpoint", device="cuda")
    songs = pipeline.generate([SongRequest(id="demo", tags="dream pop", lyrics="...")])
"""

from .backends.hf import Generation, GenerationConfig
from .constants import (
    CODE_RATE_HZ,
    CODEBOOK_SIZE,
    CONTEXT_TOKENS,
    SAMPLE_RATE,
)
from .pipeline import SongPipeline, SongResult
from .prompt import build_query
from .request import SongRequest, read_requests

__version__ = "0.1.0"

__all__ = [
    "SongPipeline",
    "SongRequest",
    "SongResult",
    "Generation",
    "GenerationConfig",
    "read_requests",
    "build_query",
    "CODEBOOK_SIZE",
    "CODE_RATE_HZ",
    "CONTEXT_TOKENS",
    "SAMPLE_RATE",
    "__version__",
]
