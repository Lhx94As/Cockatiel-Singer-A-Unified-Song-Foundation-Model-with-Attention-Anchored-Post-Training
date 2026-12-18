"""Small device helpers shared by the local inference entry points."""

import gc

import torch


def resolve_device(name: str | torch.device) -> torch.device:
    name = str(name)
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu"
        )
    if name.startswith("npu"):
        try:
            import torch_npu  # noqa: F401
        except ImportError as error:
            raise RuntimeError("NPU inference requires a matching torch-npu installation") from error
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; on Mac use --device mps or --device cpu")
    if device.type == "mps" and not torch.backends.mps.is_available():
        raise RuntimeError("MPS is unavailable; use --device cpu")
    return device


def clear_device_cache(device) -> None:
    gc.collect()
    backend = getattr(torch, torch.device(device).type, None)
    if backend is not None and hasattr(backend, "empty_cache"):
        backend.empty_cache()
