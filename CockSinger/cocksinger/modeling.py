"""The Qwen3 backbone with a split music input table.

Text and music share one output head (tied to the text embedding table), but
music IDs are *looked up* in their own table.  That asymmetry is the whole
architectural change: the 32768 codes get input representations that are free
to drift away from the text embeddings they were cloned from, while the head
stays a single tied matrix over the full vocabulary.

Shipping the class here means a checkpoint can be loaded without
``trust_remote_code``; the parameter names match the published checkpoints
(``model.embed_tokens.shared.weight`` and ``model.embed_tokens.music_input.weight``).
"""

from __future__ import annotations

import torch
from torch import nn
from transformers import AutoModelForCausalLM, Qwen3Config, Qwen3ForCausalLM

from .constants import MUSIC_VOCAB_START_ID


class MusicSplitEmbedding(nn.Module):
    """Route IDs below the music range to ``shared`` and the rest to ``music_input``."""

    def __init__(self, shared: nn.Embedding, music_vocab_start_id: int) -> None:
        super().__init__()
        if not isinstance(shared, nn.Embedding):
            raise TypeError(f"expected nn.Embedding, got {type(shared)!r}")
        if not 0 < music_vocab_start_id < shared.num_embeddings:
            raise ValueError(
                f"music start {music_vocab_start_id} is outside a vocabulary of "
                f"{shared.num_embeddings}"
            )
        self.shared = shared
        self.music_vocab_start_id = int(music_vocab_start_id)
        self.music_vocab_size = int(shared.num_embeddings - music_vocab_start_id)
        self.music_input = nn.Embedding(
            self.music_vocab_size,
            shared.embedding_dim,
            device=shared.weight.device,
            dtype=shared.weight.dtype,
        )
        with torch.no_grad():
            # Initialization only; a trained checkpoint overwrites both tables.
            self.music_input.weight.copy_(shared.weight[self.music_vocab_start_id :])

    # The tied output head reads ``.weight``; it must see the shared table.
    @property
    def weight(self) -> nn.Parameter:
        return self.shared.weight

    @property
    def num_embeddings(self) -> int:
        return self.shared.num_embeddings

    @property
    def embedding_dim(self) -> int:
        return self.shared.embedding_dim

    @property
    def padding_idx(self):
        return self.shared.padding_idx

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_music = input_ids.ge(self.music_vocab_start_id)
        # Both tables are indexed unconditionally and then selected from: a
        # data-dependent gather would break graph capture and is not faster
        # here, because a real prompt mixes text and music rows in one batch.
        music_ids = (input_ids - self.music_vocab_start_id).masked_fill(~is_music, 0)
        return torch.where(
            is_music.unsqueeze(-1), self.music_input(music_ids), self.shared(input_ids)
        )


def install_music_split(
    model: Qwen3ForCausalLM, music_vocab_start_id: int = MUSIC_VOCAB_START_ID
) -> MusicSplitEmbedding:
    """Wrap an ordinary Qwen3 embedding in place and re-tie the head."""
    current = model.model.embed_tokens
    if isinstance(current, MusicSplitEmbedding):
        if current.music_vocab_start_id != int(music_vocab_start_id):
            raise ValueError("model already uses a different music vocabulary start")
        return current
    split = MusicSplitEmbedding(current, music_vocab_start_id)
    model.model.embed_tokens = split
    model.config.tie_word_embeddings = True
    model.config.music_input_output_split = True
    model.config.music_vocab_start_id = int(music_vocab_start_id)
    model.tie_weights()
    if split.shared.weight.device.type != "meta":
        if model.lm_head.weight.data_ptr() != split.shared.weight.data_ptr():
            raise RuntimeError("the output head is not tied to the shared table")
        if split.music_input.weight.data_ptr() == split.shared.weight.data_ptr():
            raise RuntimeError("the music table must not alias the shared table")
    return split


class Qwen3MusicSplitConfig(Qwen3Config):
    """Qwen3 config carrying the music vocabulary layout."""

    model_type = "qwen3"

    def __init__(self, music_vocab_start_id: int = MUSIC_VOCAB_START_ID, **kwargs):
        super().__init__(**kwargs)
        self.music_vocab_start_id = int(music_vocab_start_id)
        self.music_input_output_split = True


class Qwen3MusicSplitForCausalLM(Qwen3ForCausalLM):
    """Qwen3 for causal LM with the split music input table installed."""

    config_class = Qwen3MusicSplitConfig

    def __init__(self, config):
        music_vocab_start_id = getattr(config, "music_vocab_start_id", None)
        if music_vocab_start_id is None:
            raise ValueError("config.music_vocab_start_id is required")
        super().__init__(config)
        install_music_split(self, int(music_vocab_start_id))


def register() -> None:
    """Make ``AutoModelForCausalLM`` able to build this architecture locally."""
    try:
        AutoModelForCausalLM.register(Qwen3MusicSplitConfig, Qwen3MusicSplitForCausalLM)
    except ValueError:
        # Already registered in this process.
        pass
