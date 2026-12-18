"""End to end: a song request in, a WAV file out.

The two stages are deliberately separable.  Generation produces codes and needs
the language model; decoding produces audio and needs the codec.  They can run
on different machines, at different times, or not at all -- codes alone are a
perfectly good artifact to keep, and re-decoding them later is cheap compared
to regenerating.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .backends.hf import Generation, GenerationConfig
from .codec.base import CodecDecoder
from .request import SongRequest, write_json


@dataclass
class SongResult:
    """What one request produced."""

    id: str
    codes: list[int]
    ended_on_eos: bool
    duration_seconds: float
    audio_path: str | None = None
    codes_path: str | None = None
    generation_seconds: float = 0.0
    decode_seconds: float = 0.0
    metadata: dict = field(default_factory=dict)

    def summary(self) -> dict:
        """Everything except the codes, which live in their own file."""
        return {
            key: value for key, value in asdict(self).items() if key != "codes"
        }


class SongPipeline:
    """A loaded generator, and optionally a loaded codec."""

    def __init__(self, generator, codec: CodecDecoder | None = None) -> None:
        self.generator = generator
        self.codec = codec
        self._deferred_codec = None

    @classmethod
    def from_pretrained(
        cls,
        model_path: str | Path,
        *,
        backend: str = "hf",
        device: str = "cuda",
        dtype: str = "auto",
        codec_root: str | Path | None = None,
        codec_device: str | None = None,
        trust_remote_code: bool = False,
        sequential_decode: bool = False,
        codec_options: dict | None = None,
        **backend_kwargs,
    ) -> SongPipeline:
        """Load the model (and codec, when ``codec_root`` is given).

        ``backend`` is ``"hf"`` for the readable reference implementation or
        ``"vllm"`` for the paged engine.  ``codec_device`` defaults to ``device``;
        put the codec on a second accelerator when both do not fit on one.
        """
        if backend == "hf":
            from .backends.hf import HFGenerator
            from .loader import load

            model, tokenizer = load(
                model_path,
                device=device,
                dtype=dtype,
                trust_remote_code=trust_remote_code,
                **backend_kwargs,
            )
            generator = HFGenerator(model, tokenizer)
        elif backend == "vllm":
            from .backends.vllm_engine import VLLMGenerator

            generator = VLLMGenerator(model_path, **backend_kwargs)
        else:
            raise ValueError(f"unknown backend {backend!r}; use 'hf' or 'vllm'")

        codec = None
        pipeline = cls(generator)
        if codec_root is not None and sequential_decode:
            pipeline._deferred_codec = (codec_root, codec_device or device, codec_options or {})
        elif codec_root is not None:
            from .codec.decoder import MusicCodecDecoder

            codec = MusicCodecDecoder.from_pretrained(
                codec_root, device=codec_device or device, **(codec_options or {})
            )
        pipeline.codec = codec
        return pipeline

    def generate(
        self,
        requests: Sequence[SongRequest],
        config: GenerationConfig | None = None,
        **kwargs,
    ) -> list[Generation]:
        """Generate codes only."""
        return self.generator.generate(requests, config or GenerationConfig(), **kwargs)

    def decode(self, generation: Generation):
        """Decode one generation's codes to a waveform."""
        if self.codec is None:
            raise RuntimeError(
                "this pipeline has no codec; load one with codec_root= to write audio"
            )
        return self.codec.decode(generation.codes)

    def run(
        self,
        requests: Sequence[SongRequest],
        output_dir: str | Path,
        config: GenerationConfig | None = None,
        *,
        save_codes: bool = True,
        **kwargs,
    ) -> list[SongResult]:
        """Generate, decode and write everything under ``output_dir``.

        Layout::

            output_dir/audio/<id>.wav
            output_dir/codes/<id>.npy
            output_dir/metadata/<id>.json

        Codes and metadata are written even when no codec is loaded, so a
        generation run is never lost because the decoder was unavailable.
        """
        from .audio import save_codes as write_codes
        from .audio import write_wav

        output_dir = Path(output_dir)
        requests = list(requests)
        if len({r.id for r in requests}) != len(requests):
            raise ValueError("Duplicate request IDs")
        for request in requests:
            for folder, suffix in (("codes", ".npy"), ("audio", ".wav"), ("metadata", ".json"), ("inputs", ".json")):
                path = output_dir / folder / (request.id + suffix)
                if path.exists():
                    raise FileExistsError(f"Output already exists: {path}")
        generations = self.generate(requests, config, **kwargs)
        # Persist every completion before loading or running the decoder.
        paths = {}
        for request, generation in zip(requests, generations, strict=True):
            if save_codes:
                paths[generation.id] = write_codes(output_dir / "codes" / f"{generation.id}.npy", generation.codes)
            write_json(output_dir / "inputs" / f"{generation.id}.json", {
                **request.to_dict(), "prompt_token_ids": generation.prompt_ids,
                "response_token_ids": generation.response_ids,
            })
            write_json(output_dir / "metadata" / f"{generation.id}.json", {
                "id": generation.id, "ended_on_eos": generation.ended_on_eos,
                "duration_seconds": generation.duration_seconds, "decode_status": "pending",
                "seed": generation.seed, **generation.metadata,
            })
        if self._deferred_codec is not None and generations:
            from .codec.decoder import MusicCodecDecoder

            root, device, options = self._deferred_codec
            self._close_generator()
            self.codec = MusicCodecDecoder.from_pretrained(root, device=device, **options)
            self._deferred_codec = None
        results: list[SongResult] = []
        for generation in generations:
            codes_path = paths.get(generation.id)
            audio_path = None
            decode_seconds = 0.0
            if self.codec is not None:
                started = time.monotonic()
                audio = self.codec.decode(generation.codes)
                decode_seconds = time.monotonic() - started
                audio_path = write_wav(output_dir / "audio" / f"{generation.id}.wav", audio)
            result = SongResult(
                id=generation.id,
                codes=generation.codes,
                ended_on_eos=generation.ended_on_eos,
                duration_seconds=generation.duration_seconds,
                audio_path=str(audio_path) if audio_path else None,
                codes_path=str(codes_path) if codes_path else None,
                generation_seconds=generation.seconds,
                decode_seconds=decode_seconds,
                metadata={
                    **generation.metadata,
                    "seed": generation.seed,
                    "prompt_tokens": generation.prompt_tokens,
                    "code_count": len(generation.codes),
                    "codec": None if self.codec is None else {
                        "steps": getattr(self.codec, "steps", None),
                        "cfg_scale": getattr(self.codec, "cfg_scale", None),
                        "seed": getattr(self.codec, "seed", None),
                    },
                },
            )
            write_json(output_dir / "metadata" / f"{generation.id}.json", result.summary())
            results.append(result)
        return results

    def close(self) -> None:
        if self.codec is not None:
            self.codec.close()
        self._close_generator()

    def _close_generator(self) -> None:
        if hasattr(self.generator, "close"):
            self.generator.close()
