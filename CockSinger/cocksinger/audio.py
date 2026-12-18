"""Writing generated audio to disk.

Output is written as it came out of the codec: 48 kHz stereo float, no peak
normalization, no fades, no silence trimming.  Anything that changes the
waveform belongs in a post-processing step you choose, not in the decoder.
"""

from __future__ import annotations

from pathlib import Path

import torch

from .constants import SAMPLE_RATE


def write_wav(
    path: str | Path,
    audio: torch.Tensor,
    *,
    sample_rate: int = SAMPLE_RATE,
    subtype: str = "FLOAT",
) -> Path:
    """Write ``[channels, samples]`` to a WAV file.

    Uses ``soundfile`` when it is installed and falls back to the standard
    library's ``wave`` module (16-bit PCM) otherwise, so a fresh checkout can
    produce audio without a compiled dependency.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if audio.ndim != 2:
        raise ValueError(f"expected [channels, samples], got {tuple(audio.shape)}")
    samples = audio.detach().float().cpu().t().contiguous().numpy()

    try:
        import soundfile
    except ImportError:
        return _write_wav_pcm16(path, samples, sample_rate)
    soundfile.write(str(path), samples, sample_rate, format="WAV", subtype=subtype)
    return path


def _write_wav_pcm16(path: Path, samples, sample_rate: int) -> Path:
    import wave

    import numpy as np

    peak = float(np.max(np.abs(samples))) if samples.size else 0.0
    if peak > 1.0:
        # 16-bit PCM cannot hold this; scaling is lossy but better than wrapping.
        samples = samples / peak
    pcm = np.clip(samples, -1.0, 1.0)
    pcm = (pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as stream:
        stream.setnchannels(samples.shape[1])
        stream.setsampwidth(2)
        stream.setframerate(sample_rate)
        stream.writeframes(pcm.tobytes())
    return path


def save_codes(path: str | Path, codes, *, as_numpy: bool | None = None) -> Path:
    """Save raw codes next to the audio, for re-decoding without re-generating."""
    import json

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    use_numpy = path.suffix == ".npy" if as_numpy is None else as_numpy
    if use_numpy:
        import numpy as np

        np.save(path, np.asarray(list(codes), dtype="<i4"))
    else:
        path.write_text(json.dumps(list(codes)), encoding="utf-8")
    return path


def load_codes(path: str | Path):
    """Read codes written by :func:`save_codes`."""
    import json

    path = Path(path)
    if path.suffix == ".npy":
        import numpy as np

        values = np.load(path, allow_pickle=False)
    else:
        import numpy as np

        values = np.asarray(json.loads(path.read_text(encoding="utf-8")))
    if values.ndim == 2 and values.shape[0] == 1:
        values = values[0]
    if values.ndim != 1 or not values.size or values.dtype.kind not in "iu":
        raise ValueError("Codes must be a nonempty integer array with shape [T] or [1, T]")
    if values.min() < 0 or values.max() >= 32768:
        raise ValueError("Expected raw codec codes in 0..32767, without EOS or LLM offsets")
    return values.tolist()
