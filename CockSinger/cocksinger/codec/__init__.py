"""The codec: semantic codes to audio.

The decoder is a diffusion model over VAE latents, conditioned on the codes the
language model produced.  :class:`MusicCodecDecoder` assembles the four stages
and handles songs longer than its 40-second window; the individual stages are
importable on their own if you want to inspect or replace one.
"""

from .base import CodecDecoder, CodecUnavailable
from .windowing import WindowPlan, crossfade, plan_windows, tile_codes

__all__ = [
    "CodecDecoder",
    "CodecUnavailable",
    "WindowPlan",
    "crossfade",
    "plan_windows",
    "tile_codes",
    "MusicCodecDecoder",
    "CodecConfig",
    "DiTConfig",
    "S2AConfig",
    "FlowMatchingDiT",
    "S2ADecoder",
    "SemanticCodebook",
    "OobleckDecoder",
]

_LAZY = {
    "MusicCodecDecoder": ".decoder",
    "CodecConfig": ".decoder",
    "DiTConfig": ".dit",
    "FlowMatchingDiT": ".dit",
    "S2AConfig": ".s2a",
    "S2ADecoder": ".s2a",
    "SemanticCodebook": ".quantizer",
    "OobleckDecoder": ".vae",
}


def __getattr__(name):
    # Imported lazily so that `import cocksinger` does not build the codec's
    # module graph for callers that only generate codes.
    module = _LAZY.get(name)
    if module is None:
        raise AttributeError(name)
    import importlib

    return getattr(importlib.import_module(module, __name__), name)
