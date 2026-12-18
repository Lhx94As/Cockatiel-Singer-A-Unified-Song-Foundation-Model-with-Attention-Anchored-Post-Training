"""Fast generation backend: paired CFG inside a vLLM v1 engine.

Same decoding contract as the transformers backend -- same prompts, same legal
vocabulary, same guidance arithmetic, one sample per song broadcast to both
branches -- but with paged KV and a batched sampler, which is worth roughly an
order of magnitude in aggregate throughput.

The engine is driven in *waves*: ``batch_pairs`` songs are submitted together,
run to completion together, and the next wave starts only after the previous one
drains.  See :mod:`cocksinger.vllm_ext.scheduler` for why.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path

from ..constants import CONTEXT_TOKENS, MUSIC_EOS_ID
from ..loader import check_contract, load_tokenizer, read_config
from ..prompt import UNCONDITIONAL_PROMPT_IDS
from ..request import SongRequest
from ..tokens import CompletionError, check_paired_completions, completion_to_codes
from ..vllm_ext import (
    MODEL_ARCHITECTURE,
    MODEL_IMPLEMENTATION,
    SCHEDULER_CLASS,
    WORKER_EXTENSION_CLASS,
)
from ..vllm_ext.pairing import pair_metadata
from .hf import Generation, GenerationConfig


class VLLMGenerator:
    """A vLLM engine configured for this model's paired CFG decoding."""

    def __init__(
        self,
        model_path: str | Path,
        *,
        batch_pairs: int = 4,
        gpu_memory_utilization: float = 0.70,
        max_model_len: int = CONTEXT_TOKENS,
        seed: int = 42,
        enforce_eager: bool = False,
        **engine_kwargs,
    ) -> None:
        from vllm import LLM, ModelRegistry

        model_path = Path(model_path)
        check_contract(read_config(model_path))
        if not 1 <= batch_pairs <= 64:
            raise ValueError("batch_pairs must be in [1, 64]")

        self.model_path = model_path
        self.batch_pairs = batch_pairs
        self.tokenizer = load_tokenizer(model_path)

        ModelRegistry.register_model(MODEL_ARCHITECTURE, MODEL_IMPLEMENTATION)
        self.llm = LLM(
            model=str(model_path),
            dtype="bfloat16",
            tensor_parallel_size=1,
            max_model_len=max_model_len,
            max_num_seqs=2 * batch_pairs,
            max_num_batched_tokens=max_model_len,
            gpu_memory_utilization=gpu_memory_utilization,
            # Each of these would break the pairing invariant; see vllm_ext.
            enable_prefix_caching=False,
            enable_chunked_prefill=False,
            scheduler_cls=SCHEDULER_CLASS,
            worker_extension_cls=WORKER_EXTENSION_CLASS,
            enforce_eager=enforce_eager,
            seed=seed,
            **engine_kwargs,
        )
        self.llm.collective_rpc("music_cfg_enable")

    def generate(
        self,
        requests: Sequence[SongRequest],
        config: GenerationConfig | None = None,
        **_,
    ) -> list[Generation]:
        from vllm import SamplingParams

        config = config or GenerationConfig()
        requests = list(requests)
        results: list[Generation] = []

        for offset in range(0, len(requests), self.batch_pairs):
            wave = requests[offset : offset + self.batch_pairs]
            wave_id = f"wave{offset}"
            prompts, parameters, budgets, seeds = [], [], [], []

            for index, request in enumerate(wave):
                prompt = request.prompt_ids(self.tokenizer)
                remaining = config.context_tokens - len(prompt)
                if remaining <= 0:
                    raise ValueError(
                        f"request {request.id!r} leaves no room in the "
                        f"{config.context_tokens}-token context"
                    )
                budget = min(remaining, config.max_new_tokens or remaining)
                seed = request.seed if request.seed is not None else config.seed + offset + index
                budgets.append(budget)
                seeds.append(seed)
                for role, ids in (("cond", prompt), ("uncond", UNCONDITIONAL_PROMPT_IDS)):
                    prompts.append({"prompt_token_ids": list(ids)})
                    parameters.append(
                        SamplingParams(
                            n=1,
                            temperature=config.temperature,
                            top_p=config.top_p,
                            top_k=config.top_k or -1,
                            repetition_penalty=1.0,
                            # Both branches share the conditional branch's budget.
                            max_tokens=budget,
                            stop_token_ids=[MUSIC_EOS_ID],
                            seed=seed,
                            detokenize=False,
                            extra_args=pair_metadata(
                                pair=request.id,
                                role=role,
                                scale=config.cfg_scale,
                                wave=wave_id,
                                wave_pairs=len(wave),
                            ),
                        )
                    )

            started = time.monotonic()
            responses = self.llm.generate(prompts, parameters, use_tqdm=False)
            elapsed = time.monotonic() - started

            for index, request in enumerate(wave):
                conditional = responses[2 * index].outputs[0]
                unconditional = responses[2 * index + 1].outputs[0]
                check_paired_completions(conditional.token_ids, unconditional.token_ids)
                if conditional.finish_reason != unconditional.finish_reason:
                    raise CompletionError(f"request {request.id!r}: branches stopped differently")
                try:
                    codes, ended = completion_to_codes(list(conditional.token_ids))
                except CompletionError as error:
                    raise CompletionError(f"request {request.id!r}: {error}") from None
                results.append(
                    Generation(
                        id=request.id,
                        codes=codes,
                        ended_on_eos=ended,
                        prompt_tokens=len(prompts[2 * index]["prompt_token_ids"]),
                        seed=seeds[index],
                        seconds=elapsed,
                        metadata={
                            "cfg_scale": config.cfg_scale,
                            "temperature": config.temperature,
                            "top_p": config.top_p,
                            "top_k": config.top_k,
                            "token_budget": budgets[index],
                            "finish_reason": conditional.finish_reason,
                            "backend": "vllm",
                            "wave": wave_id,
                        },
                        prompt_ids=prompts[2 * index]["prompt_token_ids"],
                        response_ids=list(conditional.token_ids),
                    )
                )
        return results

    def stats(self) -> list:
        """Per-worker sampler counters and peak memory."""
        return self.llm.collective_rpc("music_cfg_stats")
