"""Bounded cache and attention shapes for long MPS decoding."""

import torch.nn.functional as F
from transformers.cache_utils import StaticCache


class BucketedStaticCache(StaticCache):
    """Grow KV storage in blocks and expose a rounded-up prefix to attention.

    Unwritten positions in that prefix remain masked. No old tokens are dropped.
    Advancing in blocks avoids both a new MPS graph shape at every token and
    allocation and attention over the entire 16K budget from the first step.
    The caller sets the visible prefix before constructing the attention mask.
    """

    block_size = 512

    def __init__(self, config, max_cache_len: int):
        super().__init__(config=config, max_cache_len=min(self.block_size, max_cache_len))
        self.capacity = max_cache_len
        self.visible_length = 0

    def expose(self, length: int) -> int:
        if not 0 < length <= self.capacity:
            raise ValueError("Cache prefix exceeds its allocation")
        visible_length = min(
            self.capacity, ((length + self.block_size - 1) // self.block_size) * self.block_size
        )
        if visible_length > self.visible_length:
            for layer in self.layers:
                if layer.is_initialized:
                    extra = visible_length - layer.keys.shape[-2]
                    layer.keys = F.pad(layer.keys, (0, 0, 0, extra))
                    layer.values = F.pad(layer.values, (0, 0, 0, extra))
                layer.max_cache_len = visible_length
            self.visible_length = visible_length
        return self.visible_length

    def get_mask_sizes(self, cache_position, layer_idx: int):
        return self.visible_length, 0
