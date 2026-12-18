"""Local waveform/file to single-stream music codes. No network access on load."""

from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch

ENCODER_SAMPLE_RATE = 24000
CHUNK_SAMPLES = 40 * ENCODER_SAMPLE_RATE
FRAME_SAMPLES = ENCODER_SAMPLE_RATE // 25
DEFAULT_TOKENIZER = Path(os.environ.get(
    "COCKSINGER_MODELS_DIR", str(Path(__file__).resolve().parents[2] / "CockSinger-models")
)).expanduser() / "audio_tokenizer"


def prepare_waveform(waveform, sample_rate: int) -> torch.Tensor:
    """Accept mono [samples] or channels-first audio; return CPU stereo at 24 kHz."""
    if type(sample_rate) is not int or sample_rate <= 0:
        raise ValueError("sample_rate must be a positive integer")
    audio = torch.as_tensor(waveform, dtype=torch.float32, device="cpu")
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)
    if audio.ndim != 2 or min(audio.shape) == 0:
        raise ValueError("Expected nonempty [channels, samples] audio")
    if not torch.isfinite(audio).all():
        raise ValueError("Audio contains nonfinite samples")
    audio = audio.expand(2, -1) if audio.shape[0] == 1 else audio[:2]
    if sample_rate != ENCODER_SAMPLE_RATE:
        from torchaudio.functional import resample

        audio = resample(audio, sample_rate, ENCODER_SAMPLE_RATE)
    return audio.contiguous()


def frame_count(samples: int) -> int:
    if samples < 1:
        raise ValueError("Audio must contain at least one sample")
    # Includes one final frame even at an exact 40-second boundary.
    return samples // FRAME_SAMPLES + 1


def iter_chunks(audio: torch.Tensor, batch_size: int = 1) -> Iterator[torch.Tensor]:
    """Repeat-pad into 40s windows, without allocating a padded whole song."""
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    count = frame_count(audio.shape[-1])
    windows = (count + 999) // 1000
    positions = torch.arange(CHUNK_SAMPLES)
    for start in range(0, windows, batch_size):
        offsets = torch.arange(start, min(start + batch_size, windows)) * CHUNK_SAMPLES
        indices = (offsets[:, None] + positions) % audio.shape[-1]
        yield audio[:, indices].permute(1, 0, 2).contiguous()


class AudioTokenizer:
    """24 kHz encoder and 32768-entry quantizer; output is int64 [1, T]."""

    def __init__(self, model_dir: str | Path = DEFAULT_TOKENIZER, device: str = "cpu"):
        from safetensors.torch import load_file

        from .runtime import resolve_device
        from .tokenizer_nn import FeatureEncoder, MusicQuantizer, translate_encoder_state

        self.device = resolve_device(device)
        root = Path(model_dir).expanduser().resolve()
        paths = [root / name for name in ("encoder.safetensors", "quantizer.safetensors")]
        for path in paths:
            if not path.is_file() or path.stat().st_size < 1024:
                raise FileNotFoundError(f"Missing tokenizer weights (or LFS pointer): {path}")
        self.encoder = FeatureEncoder()
        self.encoder.load_state_dict(translate_encoder_state(load_file(paths[0])), strict=True)
        self.encoder.eval().requires_grad_(False)
        self.encoder.subsampler.to(self.device)
        self.encoder.temporal.to(self.device)
        self.quantizer = MusicQuantizer()
        self.quantizer.load_released_state(load_file(paths[1]))
        self.quantizer.eval().requires_grad_(False).to(self.device)

    @torch.inference_mode()
    def encode(self, waveform, batch_size: int = 1, *, sample_rate: int = 24000) -> np.ndarray:
        if self.encoder is None:
            raise RuntimeError("Tokenizer is closed")
        audio = prepare_waveform(waveform, sample_rate)
        target = frame_count(audio.shape[-1])
        output = []
        for batch in iter_chunks(audio, batch_size):
            features = self.encoder(batch)
            codes = self.quantizer(features)
            if codes.shape != (len(batch), 1000):
                raise RuntimeError(f"Encoder must yield 1000 codes per 40s; got {codes.shape}")
            output.append(codes.flatten().cpu())
        return torch.cat(output)[:target].numpy().reshape(1, -1).astype(np.int64)

    def encode_file(self, path: str | Path, batch_size: int = 1) -> np.ndarray:
        import soundfile as sf

        data, rate = sf.read(path, dtype="float32", always_2d=True)
        return self.encode(data.T, batch_size, sample_rate=rate)

    def close(self) -> None:
        from .runtime import clear_device_cache

        self.encoder = None
        self.quantizer = None
        clear_device_cache(self.device)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
