"""vLLM model definition: stock Qwen3 kernels plus the split music input table.

Two deviations from the stock class, both of them about the vocabulary:

* music IDs are looked up in their own embedding table, while the output head
  stays tied to the text table;
* ``compute_logits`` only projects the 32769 reachable rows.  A full 184448-row
  projection would spend the dominant decode matmul on text logits that are
  masked away one line later -- about a 5.6x saving on that matmul.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn
from vllm.distributed import get_tensor_model_parallel_world_size
from vllm.model_executor.layers.vocab_parallel_embedding import VocabParallelEmbedding
from vllm.model_executor.models.qwen3 import Qwen3ForCausalLM

from ..constants import CODE_END_ID, CODE_START_ID, MUSIC_EOS_ID


class MusicSplitEmbedding(nn.Module):
    """Text IDs read the shared table; music IDs read the learned music table."""

    def __init__(
        self,
        shared: VocabParallelEmbedding,
        *,
        music_vocab_start_id: int,
        vocab_size: int,
        quant_config=None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        if not isinstance(shared, VocabParallelEmbedding):
            raise TypeError(f"expected VocabParallelEmbedding, got {type(shared)!r}")
        if not 0 < music_vocab_start_id < vocab_size:
            raise ValueError(
                f"music start {music_vocab_start_id} is outside a vocabulary of {vocab_size}"
            )
        self.shared = shared
        self.music_vocab_start_id = int(music_vocab_start_id)
        self.music_vocab_size = int(vocab_size - music_vocab_start_id)
        self.music_input = VocabParallelEmbedding(
            self.music_vocab_size,
            embedding_dim=shared.embedding_dim,
            org_num_embeddings=self.music_vocab_size,
            quant_config=quant_config,
            prefix=f"{prefix}.music_input" if prefix else "music_input",
        )

    @property
    def weight(self):
        # The head is tied to the shared table only; music_input is input-side.
        return self.shared.weight

    @property
    def embedding_dim(self) -> int:
        return self.shared.embedding_dim

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        is_music = input_ids.ge(self.music_vocab_start_id)
        music_ids = (input_ids - self.music_vocab_start_id).masked_fill(~is_music, 0)
        return torch.where(
            is_music.unsqueeze(-1), self.music_input(music_ids), self.shared(input_ids)
        )


class MusicSplitForCausalLM(Qwen3ForCausalLM):
    """Qwen3 for vLLM with the checkpoint's split input lookup."""

    def __init__(self, *, vllm_config, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix)
        config = vllm_config.model_config.hf_config
        if not getattr(config, "music_input_output_split", False):
            raise ValueError("this checkpoint does not declare music_input_output_split")
        if get_tensor_model_parallel_world_size() != 1:
            raise ValueError("the music split adapter requires tensor_parallel_size=1")
        shared = self.model.embed_tokens
        if self.lm_head is not shared:
            raise RuntimeError("expected the output head to be tied to the shared table")
        self.model.embed_tokens = MusicSplitEmbedding(
            shared,
            music_vocab_start_id=int(config.music_vocab_start_id),
            vocab_size=int(config.vocab_size),
            quant_config=vllm_config.quant_config,
            prefix=f"{prefix}.model.embed_tokens" if prefix else "model.embed_tokens",
        )

    def load_weights(self, weights):
        """Accept checkpoints that store the tied table with or without the wrapper."""

        def remapped():
            for name, tensor in weights:
                if name == "model.embed_tokens.weight":
                    name = "model.embed_tokens.shared.weight"
                yield name, tensor

        return super().load_weights(remapped())

    def compute_logits(self, hidden_states: torch.Tensor):
        # Two contiguous slices of the live tied weight, so nothing here can go
        # stale relative to the embedding table.
        weight = self.lm_head.weight
        vocabulary = int(self.config.vocab_size)
        logits = hidden_states.new_full((*hidden_states.shape[:-1], vocabulary), -torch.inf)
        logits[..., MUSIC_EOS_ID : MUSIC_EOS_ID + 1] = F.linear(
            hidden_states, weight[MUSIC_EOS_ID : MUSIC_EOS_ID + 1]
        )
        logits[..., CODE_START_ID : CODE_END_ID + 1] = F.linear(
            hidden_states, weight[CODE_START_ID : CODE_END_ID + 1]
        )
        return logits
