"""Generation backends: a readable reference and a fast paged engine."""

from .hf import Generation, GenerationConfig, HFGenerator

__all__ = ["Generation", "GenerationConfig", "HFGenerator", "VLLMGenerator"]


def __getattr__(name):
    if name == "VLLMGenerator":
        from .vllm_engine import VLLMGenerator

        return VLLMGenerator
    raise AttributeError(name)
