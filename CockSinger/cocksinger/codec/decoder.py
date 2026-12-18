"""The codec: semantic codes in, 48 kHz stereo out.

Four stages, in order:

1. **Codebook lookup** turns each code into a 1024-dimensional conditioning
   vector (:mod:`cocksinger.codec.quantizer`).
2. **Semantic to acoustic** predicts the timbre detail the codes do not carry
   and adds it back (:mod:`cocksinger.codec.s2a`).
3. **Diffusion** integrates a flow from noise to VAE latents, conditioned on
   that embedding (:mod:`cocksinger.codec.dit`).
4. **The autoencoder decoder** lifts 25 Hz latents to a 48 kHz waveform
   (:mod:`cocksinger.codec.vae`).

Songs longer than the diffusion model's 40-second window are decoded as
overlapping windows, each conditioned on its predecessor's tail latents and
crossfaded over the overlap (:mod:`cocksinger.codec.windowing`).
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import torch

from ..constants import (
    AUDIO_CHANNELS,
    CODE_RATE_HZ,
    DEFAULT_CODEC_CFG_SCALE,
    DEFAULT_CODEC_RHO,
    DEFAULT_CODEC_STEPS,
    DEFAULT_CODEC_WINDOW_SECONDS,
    SAMPLE_RATE,
    SAMPLES_PER_CODE,
)
from .base import CodecDecoder, CodecUnavailable
from .dit import DiTConfig, FlowMatchingDiT
from .quantizer import SemanticCodebook
from .s2a import S2AConfig, S2ADecoder
from .vae import OobleckDecoder
from .weights import (
    CheckpointError,
    extract_dit,
    extract_s2a,
    extract_semantic,
    extract_vae_decoder,
    load_checkpoint,
    load_into,
)
from .windowing import crossfade, plan_windows, tile_codes

#: Name of the single-file weight bundle inside a released codec directory.
BUNDLE_NAME = "codec.safetensors"
CONFIG_NAME = "config.json"

#: Where each piece lives in the original training layout, most specific first.
TRAINING_LAYOUT = {
    "dit": ("ckpts/dit/*.pt",),
    "semantic": ("ckpts/semantic_token/*/*.pt",),
    "vae": ("ckpts/vae/*.ckpt",),
    "vae_config": ("ckpts/vae/stable_audio_1920_vae.json", "ckpts/vae/*.json"),
}


def _resolve(root: Path, patterns: Sequence[str], override: str | None, label: str) -> Path:
    if override:
        path = Path(override).expanduser().resolve()
        if not path.exists():
            raise CodecUnavailable(f"{label}: {path} does not exist")
        return path
    ambiguous = None
    for pattern in patterns:
        matches = sorted(root.glob(pattern))
        if len(matches) == 1:
            return matches[0].resolve()
        if matches:
            ambiguous = (pattern, matches)
    if ambiguous is not None:
        pattern, matches = ambiguous
        raise CodecUnavailable(
            f"{label}: {pattern!r} matches {len(matches)} files under {root} "
            f"({', '.join(m.name for m in matches[:4])}). Pass an explicit path."
        )
    raise CodecUnavailable(
        f"{label}: nothing matches {patterns[0]!r} under {root}. Pass an explicit path "
        f"if your codec release uses a different layout."
    )


@dataclass
class CodecConfig:
    """Everything needed to rebuild the codec's modules."""

    dit: DiTConfig
    s2a: S2AConfig
    codebook_size: int = 32768
    codebook_dim: int = 32
    vae: dict | None = None

    @classmethod
    def default(cls) -> CodecConfig:
        return cls(dit=DiTConfig(), s2a=S2AConfig())

    @classmethod
    def from_dict(cls, values: dict) -> CodecConfig:
        return cls(
            dit=DiTConfig.from_mapping(values.get("dit", {})),
            s2a=S2AConfig(**values.get("s2a", {})),
            codebook_size=values.get("codebook_size", 32768),
            codebook_dim=values.get("codebook_dim", 32),
            vae=values.get("vae"),
        )

    def to_dict(self) -> dict:
        return {
            "dit": vars(self.dit),
            "s2a": vars(self.s2a),
            "codebook_size": self.codebook_size,
            "codebook_dim": self.codebook_dim,
            "vae": self.vae,
        }


class MusicCodecDecoder(CodecDecoder):
    """Render the language model's codes as audio."""

    sample_rate = SAMPLE_RATE
    channels = AUDIO_CHANNELS

    def __init__(
        self,
        semantic: SemanticCodebook,
        s2a: S2ADecoder,
        dit: FlowMatchingDiT,
        vae: OobleckDecoder,
        *,
        device: str = "cuda",
        steps: int = DEFAULT_CODEC_STEPS,
        cfg_scale: float = DEFAULT_CODEC_CFG_SCALE,
        rho: float = DEFAULT_CODEC_RHO,
        window_seconds: int = DEFAULT_CODEC_WINDOW_SECONDS,
        autocast_dtype: torch.dtype | None = torch.float16,
        seed: int | None = 20260909,
    ) -> None:
        from ..runtime import resolve_device

        self.device = resolve_device(device)
        self.steps = int(steps)
        self.cfg_scale = float(cfg_scale)
        self.rho = float(rho)
        self.window_frames = int(window_seconds * CODE_RATE_HZ)
        self.autocast_dtype = autocast_dtype
        self.seed = seed

        self.semantic = semantic.eval().requires_grad_(False).to(self.device)
        self.s2a = s2a.eval().requires_grad_(False).to(self.device)
        self.dit = dit.eval().requires_grad_(False).to(self.device)
        # The autoencoder stays in float32: it is a small fraction of the compute
        # and the last stage before audio, where 16-bit rounding is audible.
        self.vae = vae.eval().requires_grad_(False).float().to(self.device)

        # The decoder's own upsampling factor defines the output rate, rather
        # than a constant that could silently disagree with the weights.
        self.samples_per_code = int(getattr(vae, "upsample_ratio", SAMPLES_PER_CODE))
        self.sample_rate = self.samples_per_code * CODE_RATE_HZ

    # -- construction ------------------------------------------------------

    @classmethod
    def from_pretrained(
        cls, path: str | Path, **kwargs
    ) -> MusicCodecDecoder:
        """Load a released bundle, or an original training checkout.

        A directory holding ``codec.safetensors`` is a released bundle.  A
        directory holding ``ckpts/`` is the original layout, and is read
        directly -- slower, because those files are mostly optimizer state, but
        it means the published weights work without a conversion step.
        """
        path = Path(path).expanduser().resolve()
        if (path / BUNDLE_NAME).is_file():
            return cls.from_bundle(path, **kwargs)
        if (path / "ckpts").is_dir():
            return cls.from_training_checkpoints(path, **kwargs)
        raise CodecUnavailable(
            f"{path} is neither a released codec bundle (no {BUNDLE_NAME}) nor an "
            f"original checkout (no ckpts/ directory)"
        )

    @classmethod
    def from_bundle(cls, path: str | Path, *, device: str = "cuda", **kwargs) -> MusicCodecDecoder:
        """Load the single-file bundle written by the conversion script."""
        path = Path(path)
        config = CodecConfig.default()
        if (path / CONFIG_NAME).is_file():
            config = CodecConfig.from_dict(json.loads((path / CONFIG_NAME).read_text()))
        tensors = load_checkpoint(path / BUNDLE_NAME)

        def part(prefix: str) -> dict:
            return {
                key[len(prefix) :]: value
                for key, value in tensors.items()
                if key.startswith(prefix)
            }

        semantic = SemanticCodebook(
            codebook_size=config.codebook_size, codebook_dim=config.codebook_dim,
            hidden_size=config.dit.in_channels_c,
        )
        semantic.load_tensors(tensors["semantic.embedding"], tensors["semantic.proj_out.weight"])
        s2a = S2ADecoder(config.s2a)
        load_into(s2a, part("s2a."), label="semantic-to-acoustic decoder")
        dit = FlowMatchingDiT(config.dit)
        load_into(dit, part("dit."), label="diffusion transformer")
        vae = (
            OobleckDecoder.from_config(config.vae) if config.vae else OobleckDecoder()
        )
        load_into(vae, part("vae."), label="autoencoder decoder")
        return cls(semantic, s2a, dit, vae, device=device, **kwargs)

    @classmethod
    def from_training_checkpoints(
        cls,
        root: str | Path,
        *,
        device: str = "cuda",
        dit_path: str | None = None,
        semantic_path: str | None = None,
        vae_path: str | None = None,
        vae_config_path: str | None = None,
        config: CodecConfig | None = None,
        **kwargs,
    ) -> MusicCodecDecoder:
        """Assemble the codec straight from the original training checkpoints."""
        root = Path(root).expanduser().resolve()
        overrides = {
            "dit": dit_path,
            "semantic": semantic_path,
            "vae": vae_path,
            "vae_config": vae_config_path,
        }
        paths = {
            name: _resolve(root, patterns, overrides[name], name)
            for name, patterns in TRAINING_LAYOUT.items()
        }
        config = config or CodecConfig.default()

        vae_config = json.loads(paths["vae_config"].read_text(encoding="utf-8"))
        vae = OobleckDecoder.from_config(vae_config)
        load_into(vae, extract_vae_decoder(load_checkpoint(paths["vae"])), label="autoencoder decoder")

        semantic = SemanticCodebook(
            codebook_size=config.codebook_size, codebook_dim=config.codebook_dim,
            hidden_size=config.dit.in_channels_c,
        )
        semantic.load_tensors(*extract_semantic(load_checkpoint(paths["semantic"])))

        # One 21 GB read serves both the transformer and the S2A decoder.
        checkpoint = load_checkpoint(paths["dit"])
        dit = FlowMatchingDiT(config.dit)
        load_into(dit, extract_dit(checkpoint), label="diffusion transformer")
        s2a = S2ADecoder(config.s2a)
        load_into(s2a, extract_s2a(checkpoint), label="semantic-to-acoustic decoder")
        del checkpoint

        return cls(semantic, s2a, dit, vae, device=device, **kwargs)

    # -- decoding ----------------------------------------------------------

    def _generator(self) -> torch.Generator | None:
        if self.seed is None:
            return None
        generator = torch.Generator(device="cpu")
        generator.manual_seed(int(self.seed))
        return generator

    @torch.inference_mode()
    def decode(self, codes: Sequence[int], *, progress: bool = False) -> torch.Tensor:
        """Decode one code sequence to ``[2, len(codes) * 1920]`` at 48 kHz."""
        codes = list(codes)
        if not codes:
            raise ValueError("cannot decode an empty code sequence")
        plan = plan_windows(len(codes), window_frames=self.window_frames)
        padded = torch.tensor(
            tile_codes(codes, plan.padded_frames), dtype=torch.long, device=self.device
        ).unsqueeze(0)

        generator = self._generator()
        use_autocast = self.autocast_dtype is not None and self.device.type != "cpu"
        latents: list[torch.Tensor] = []
        with torch.autocast(
            device_type=self.device.type,
            dtype=self.autocast_dtype or torch.float16,
            enabled=use_autocast,
        ):
            for start in plan.starts:
                window = padded[:, start : start + plan.window_frames]
                conditioning = self.s2a.refine(self.semantic(window))
                context, context_length = None, 0
                if latents:
                    # Condition on the previous window's tail so the two agree
                    # across the region they will be crossfaded over.
                    tail = latents[-1][:, :, -plan.overlap_frames :]
                    context = torch.zeros(
                        tail.shape[0], tail.shape[1], plan.window_frames,
                        device=tail.device, dtype=tail.dtype,
                    )
                    context[:, :, : plan.overlap_frames] = tail
                    context_length = plan.overlap_frames
                latents.append(
                    self.dit.sample(
                        conditioning,
                        steps=self.steps,
                        cfg_scale=self.cfg_scale,
                        rho=self.rho,
                        context_latents=context,
                        context_length=context_length,
                        generator=generator,
                        progress=progress,
                    )
                )

        audio = None
        for latent in latents:
            rendered = self.vae(latent.float()).squeeze(0).detach().float().cpu()
            if audio is None:
                audio = rendered
                continue
            per_frame = rendered.shape[-1] // plan.window_frames
            audio = crossfade(audio, rendered, plan.overlap_frames * per_frame)

        expected = len(codes) * self.samples_per_code
        if audio.shape[0] != self.channels or audio.shape[-1] < expected:
            raise RuntimeError(
                f"codec produced {tuple(audio.shape)}, expected {self.channels} x {expected}"
            )
        audio = audio[:, :expected].contiguous()
        if not torch.isfinite(audio).all():
            raise RuntimeError("codec waveform contains non-finite samples")
        return audio

    def close(self) -> None:
        for name in ("semantic", "s2a", "dit", "vae"):
            module = getattr(self, name, None)
            if module is not None:
                module.to("cpu")
        backend = getattr(torch, self.device.type, None)
        if backend is not None and hasattr(backend, "empty_cache"):
            backend.empty_cache()


__all__ = [
    "BUNDLE_NAME",
    "CONFIG_NAME",
    "CheckpointError",
    "CodecConfig",
    "MusicCodecDecoder",
]
