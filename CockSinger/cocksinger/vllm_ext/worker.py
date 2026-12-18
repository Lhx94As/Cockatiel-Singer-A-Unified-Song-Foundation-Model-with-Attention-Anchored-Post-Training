"""Worker-side hook: merge each pair's logits and sample once per song.

vLLM samples one token per row.  This model needs one token per *pair*: the
guided distribution is a function of both branches, and the sampled token is
written into both histories.  The extension replaces the runner's private
``_sample`` with a paired version that

1. slices out the two branches by declared identity,
2. blends their logits over the legal music vocabulary only,
3. samples once per pair using the conditional row's sampling metadata,
4. expands each result back into both row slots.

Everything else -- attention kernels, paged KV, graph capture, the sampler
itself -- is stock vLLM.
"""

from __future__ import annotations

from dataclasses import replace
from types import MethodType

import torch

# Engine processes are spawned and do not inherit the parent's dynamic model
# registry. This module is imported before the model is loaded, so registering
# here is what makes the architecture resolvable in the worker.
from vllm import ModelRegistry

from ..constants import CODE_END_ID, CODE_START_ID, MUSIC_EOS_ID
from . import MODEL_ARCHITECTURE, MODEL_IMPLEMENTATION
from .pairing import pair_rows, require

ModelRegistry.register_model(MODEL_ARCHITECTURE, MODEL_IMPLEMENTATION)

#: EOS plus the contiguous code range; nothing else may ever be sampled.
LEGAL_RANGES = ((MUSIC_EOS_ID, MUSIC_EOS_ID + 1), (CODE_START_ID, CODE_END_ID + 1))


def merge_legal_logits(logits, conditional_rows, unconditional_rows, scales):
    """Blend both branches over the legal ranges, leaving the rest at -inf.

    The illegal entries are already ``-inf`` coming out of the model, and
    ``-inf - -inf`` is NaN, so the blend is computed range by range instead of
    over the whole row.  The arithmetic matches the eager reference: the
    difference in model dtype, only the scaling promoted to float32.
    """
    require(logits.ndim == 2 and logits.shape[-1] > CODE_END_ID, "unexpected logits geometry")
    conditional = logits.index_select(0, conditional_rows)
    unconditional = logits.index_select(0, unconditional_rows)
    merged = torch.full_like(conditional, -torch.inf)
    scale = torch.as_tensor(scales, device=logits.device, dtype=torch.float32).unsqueeze(1)
    for start, stop in LEGAL_RANGES:
        c, u = conditional[:, start:stop], unconditional[:, start:stop]
        guided = u + (scale * (c - u).float()).to(c.dtype)
        merged[:, start:stop] = torch.where(scale == 1, c, guided)
    return merged


def select_metadata(metadata, indices, index_tensor):
    """Narrow the batch's sampling metadata to the conditional rows.

    The unconditional rows' generators are never advanced -- exactly one sample
    is drawn per pair -- so a song's RNG stream depends only on its own seed.
    """
    from vllm.v1.sample.logits_processor.state import LogitsProcessors

    require(metadata.no_penalties and metadata.max_num_logprobs is None, "penalties/logprobs unsupported")
    require(
        metadata.allowed_token_ids_mask is None and not metadata.bad_words_token_ids,
        "unexpected constraint metadata",
    )
    require(not any(metadata.spec_token_ids or []), "speculative metadata is forbidden")
    narrowed = {
        field: (None if getattr(metadata, field) is None else getattr(metadata, field).index_select(0, index_tensor))
        for field in (
            "temperature",
            "top_p",
            "top_k",
            "frequency_penalties",
            "presence_penalties",
            "repetition_penalties",
        )
    }
    return replace(
        metadata,
        **narrowed,
        generators={
            new: metadata.generators[old]
            for new, old in enumerate(indices)
            if old in metadata.generators
        },
        output_token_ids=[metadata.output_token_ids[i] for i in indices] if metadata.output_token_ids else [],
        prompt_token_ids=None,
        spec_token_ids=None,
        logitsprocs=LogitsProcessors(),
    )


def paired_sample(runner, logits, spec_decode_metadata):
    from vllm.v1.outputs import SamplerOutput

    require(spec_decode_metadata is None, "speculation cannot be combined with paired sampling")
    batch = runner.input_batch
    require(logits.shape[0] == len(batch.req_ids), "partial or expanded logits are unsupported")
    require(getattr(runner, "num_discarded_requests", 0) == 0, "partial prefills cannot be sampled")

    requests = [runner.requests[rid] for rid in batch.req_ids]
    signature = tuple(batch.req_ids)
    if runner._cfg_mapping is None or runner._cfg_mapping[0] != signature:
        pairs = pair_rows(requests)
        conditional = [c for c, _, _ in pairs]
        # Each pair samples once; this scatters that sample back to both rows.
        expansion = [0] * len(signature)
        for position, (c, u, _) in enumerate(pairs):
            expansion[c] = expansion[u] = position
        runner._cfg_mapping = (
            signature,
            conditional,
            torch.tensor(conditional, device=logits.device, dtype=torch.long),
            torch.tensor([u for _, u, _ in pairs], device=logits.device, dtype=torch.long),
            torch.tensor(expansion, device=logits.device, dtype=torch.long),
            [s for _, _, s in pairs],
        )
    _, conditional, cond_index, uncond_index, expansion, scales = runner._cfg_mapping

    guided = merge_legal_logits(logits, cond_index, uncond_index, scales)
    metadata = select_metadata(batch.sampling_metadata, conditional, cond_index)
    output = runner.sampler(logits=guided, sampling_metadata=metadata)
    require(output.logprobs_tensors is None, "this entrypoint does not export logprobs")

    runner._cfg_steps += 1
    runner._cfg_samples += len(conditional)
    return SamplerOutput(
        sampled_token_ids=output.sampled_token_ids.index_select(0, expansion),
        logprobs_tensors=None,
    )


def _peak_memory_bytes():
    """Peak allocated bytes on whichever accelerator backend torch is using."""
    for name in ("cuda", "npu", "xpu"):
        backend = getattr(torch, name, None)
        if backend is not None and getattr(backend, "is_available", bool)():
            return backend.max_memory_allocated()
    return None


class MusicCFGWorkerExtension:
    """RPC surface for enabling paired sampling and reading its counters."""

    def music_cfg_enable(self):
        runner = self.model_runner
        require(
            type(runner.model).__name__ == "MusicSplitForCausalLM",
            "the engine loaded a different architecture; the music input table would be lost",
        )
        require(
            not getattr(runner, "use_async_scheduling", False)
            and getattr(runner, "speculative_config", None) is None,
            "async scheduling and speculative decoding are forbidden",
        )
        require(not hasattr(runner, "_cfg_original_sample"), "paired CFG is already enabled")
        require(not runner.requests, "enable paired CFG before submitting requests")
        runner._cfg_original_sample = runner._sample
        runner._cfg_mapping = None
        runner._cfg_steps = 0
        runner._cfg_samples = 0
        runner._sample = MethodType(paired_sample, runner)
        return {"enabled": True, "cfg_compute_dtype": "model"}

    def music_cfg_stats(self):
        """Counters worth checking after a run.

        ``sampled_tokens`` must equal the number of tokens the engine returned
        for the conditional branches alone.  If it is twice that, the companion
        branches are being sampled too and the pairing has come apart.
        """
        runner = self.model_runner
        stats = {"steps": runner._cfg_steps, "sampled_tokens": runner._cfg_samples}
        peak = _peak_memory_bytes()
        if peak is not None:
            stats["peak_memory_allocated_bytes"] = peak
        return stats
