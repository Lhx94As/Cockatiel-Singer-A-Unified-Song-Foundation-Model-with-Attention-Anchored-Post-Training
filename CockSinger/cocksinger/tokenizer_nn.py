"""Inference modules for the 24 kHz music encoder weight bundle.

This implementation is written locally from the observed model contract. The
checkpoint name translation lives here, independently of the public API.
"""

from __future__ import annotations

import re

import torch
from torch import nn


class ResidualReduction(nn.Module):
    def __init__(self, input_channels: int, channels: int) -> None:
        super().__init__()
        self.first = nn.Conv2d(input_channels, channels, 3, stride=2, padding=1)
        self.first_norm = nn.BatchNorm2d(channels)
        self.second = nn.Conv2d(channels, channels, 3, padding=1)
        self.second_norm = nn.BatchNorm2d(channels)
        self.shortcut = nn.Conv2d(input_channels, channels, 3, stride=2, padding=1)
        self.shortcut_norm = nn.BatchNorm2d(channels)

    def forward(self, x):
        residual = self.shortcut_norm(self.shortcut(x))
        x = self.first_norm(self.first(x)).relu()
        x = self.second_norm(self.second(x))
        return (x + residual).relu()


class SpectralReduction(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.Sequential(ResidualReduction(1, 512), ResidualReduction(512, 512))
        self.output = nn.Linear(512 * 32, 1024)

    def forward(self, mel):
        x = self.blocks(mel.unsqueeze(1))
        return self.output(x.permute(0, 3, 1, 2).flatten(2))


class SpectralFeatures(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from torchaudio.transforms import AmplitudeToDB, MelSpectrogram

        self.mel = MelSpectrogram(sample_rate=24000, n_fft=2048, hop_length=240, n_mels=128)
        self.decibels = AmplitudeToDB(stype="power")

    def forward(self, stereo):
        # STFT remains on CPU, including when the neural encoder is accelerated.
        x = stereo.to(device="cpu", dtype=torch.float32)
        divisor = (x.abs().amax(-1, keepdim=True) / 0.9).clamp_min(1)
        x = (x / divisor).mean(dim=1)
        x = x[..., : (x.shape[-1] // 960) * 960]
        mel = self.decibels(self.mel(x))[..., :-1]
        return (mel - 6.768444971712967) / 18.417922652295623


class FeatureEncoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        from transformers import Wav2Vec2ConformerConfig
        from transformers.models.wav2vec2_conformer.modeling_wav2vec2_conformer import (
            Wav2Vec2ConformerEncoder,
        )

        self.frontend = SpectralFeatures()
        self.subsampler = SpectralReduction()
        # Only fields used by the encoder are specified; no CTC or audio heads.
        config = Wav2Vec2ConformerConfig(
            hidden_size=1024, num_hidden_layers=12, num_attention_heads=16,
            intermediate_size=4096, hidden_act="swish", layer_norm_eps=1e-5,
            conv_depthwise_kernel_size=31, position_embeddings_type="rotary",
            rotary_embedding_base=10000, layerdrop=0.0,
        )
        self.temporal = Wav2Vec2ConformerEncoder(config)

    def forward(self, stereo):
        mel = self.frontend(stereo)
        device = next(self.subsampler.parameters()).device
        x = self.subsampler(mel.to(device))
        # This is the state after six blocks, before final output normalization.
        return self.temporal(x, output_hidden_states=True).hidden_states[6]


def translate_encoder_state(state):
    """Translate released tensor names, rejecting collisions before strict load."""
    translated = {}
    block_names = {
        "conv1": "first", "bn1": "first_norm", "conv2": "second",
        "bn2": "second_norm", "conv3": "shortcut", "bn3": "shortcut_norm",
    }
    for name, value in state.items():
        if name.startswith("preprocessor_melspec_2048.mel_stft."):
            name = name.replace("preprocessor_melspec_2048.mel_stft.", "frontend.mel.", 1)
        elif name.startswith("conv.linear."):
            name = name.replace("conv.linear.", "subsampler.output.", 1)
        elif name.startswith("conformer."):
            name = name.replace("conformer.", "temporal.", 1)
        else:
            match = re.fullmatch(r"conv\.conv\.(\d+)\.(conv[123]|bn[123])\.(.+)", name)
            if match:
                block, module, suffix = match.groups()
                name = f"subsampler.blocks.{block}.{block_names[module]}.{suffix}"
        if name in translated:
            raise ValueError(f"Duplicate encoder parameter: {name}")
        translated[name] = value
    return translated


class MusicQuantizer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.project = nn.Linear(1024, 32, bias=False)
        self.codebook = nn.Embedding(32768, 32)
        self.reconstruct = nn.Linear(32, 1024, bias=False)

    def forward(self, features, *, distance_batch_size: int = 256):
        if distance_batch_size < 1:
            raise ValueError("distance_batch_size must be positive")
        device_type = features.device.type
        with torch.autocast(device_type, dtype=torch.float16, enabled=device_type != "cpu"):
            vectors = self.project(features).float()
        book = self.codebook.weight.float()
        choices = []
        # Bound the distance matrix independently of the audio batch size.
        with torch.autocast(device_type, enabled=False):
            book_norm = book.square().sum(-1)
            for part in vectors.reshape(-1, 32).split(distance_batch_size):
                scores = -part.square().sum(-1, keepdim=True) - book_norm + 2 * (part @ book.T)
                choices.append(scores.argmax(-1))
        return torch.cat(choices).reshape(features.shape[:2])

    def load_released_state(self, state):
        names = {
            "vq.embedding.weight": "codebook.weight",
            "vq_proj_in.weight": "project.weight",
            "vq_proj_out.weight": "reconstruct.weight",
        }
        self.load_state_dict({names.get(k, k): v for k, v in state.items()}, strict=True)
