"""Reference generator: paired classifier-free guidance on plain transformers.

Two branches run per song -- one with the full request, one with the frozen
empty condition -- and they must stay in lockstep.  Each step samples **one**
token from the guided distribution and appends it to *both* histories, so the
unconditional branch predicts the same music the conditional branch is
producing.  Sampling each branch separately would make the guidance meaningless
after the first few tokens.

This backend is the readable definition of the decoding contract.  It runs
anywhere torch runs; for throughput use the vLLM backend, which implements the
same arithmetic inside a paged engine.
"""

from __future__ import annotations

import inspect
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from functools import lru_cache

import torch

from ..constants import (
    CONTEXT_TOKENS,
    DEFAULT_CFG_SCALE,
    DEFAULT_TEMPERATURE,
    DEFAULT_TOP_K,
    DEFAULT_TOP_P,
    MUSIC_EOS_ID,
    MUSIC_PAD_ID,
    seconds_for_codes,
)
from ..prompt import UNCONDITIONAL_PROMPT_IDS
from ..request import SongRequest
from ..sampling import apply_cfg, candidate_to_token, gather_candidates, sample
from ..tokens import CompletionError, completion_to_codes


@dataclass
class GenerationConfig:
    """Decoding settings.  The defaults are the frozen evaluation recipe."""

    cfg_scale: float = DEFAULT_CFG_SCALE
    temperature: float = DEFAULT_TEMPERATURE
    top_p: float = DEFAULT_TOP_P
    top_k: int = DEFAULT_TOP_K
    #: ``None`` means "all remaining context", which is the production default.
    #: Set it only to cap a diagnostic run; it is not a duration control.
    max_new_tokens: int | None = None
    context_tokens: int = CONTEXT_TOKENS
    seed: int = 20260910
    cache_implementation: str = "auto"

    def __post_init__(self) -> None:
        if not 1.0 <= self.cfg_scale <= 3.0:
            raise ValueError("cfg_scale must be in [1, 3]")
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must not be negative")
        if not 0 < self.top_p <= 1:
            raise ValueError("top_p must be in (0, 1]")
        if type(self.top_k) is not int or not 0 <= self.top_k <= 32769:
            raise ValueError("top_k must be an integer in 0..32769 (0 disables top-k)")
        if type(self.context_tokens) is not int or not 1 <= self.context_tokens <= CONTEXT_TOKENS:
            raise ValueError("context_tokens must be in 1..16384")
        if self.max_new_tokens is not None and (
            type(self.max_new_tokens) is not int or not 0 < self.max_new_tokens <= self.context_tokens
        ):
            raise ValueError("max_new_tokens must be in (0, context_tokens]")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("seed must fit in 32 unsigned bits")
        if self.cache_implementation not in {"auto", "dynamic", "static"}:
            raise ValueError("cache_implementation must be auto, dynamic or static")


@dataclass
class Generation:
    """One finished song, as codec codes."""

    id: str
    codes: list[int]
    ended_on_eos: bool
    prompt_tokens: int
    seed: int
    seconds: float = 0.0
    metadata: dict = field(default_factory=dict)
    prompt_ids: list[int] = field(default_factory=list)
    response_ids: list[int] = field(default_factory=list)

    @property
    def duration_seconds(self) -> float:
        return seconds_for_codes(len(self.codes))


@lru_cache(maxsize=4)
def _last_logits_keyword(forward) -> str | None:
    """Find this transformers release's "only compute the last logits" keyword.

    Full-sequence logits over a 184K vocabulary dominate prefill memory -- a
    2000-token prompt costs about 1.5 GiB per row -- and every position but the
    last is thrown away.  The keyword was renamed between releases, and model
    forwards accept ``**kwargs``, so an unknown name is silently ignored rather
    than raising; inspect the signature instead of guessing.
    """
    parameters = inspect.signature(forward).parameters
    for keyword in ("logits_to_keep", "num_logits_to_keep"):
        if keyword in parameters:
            return keyword
    return None


def _forward(model, **kwargs):
    """Forward pass that only materializes the logits we actually sample from."""
    keyword = _last_logits_keyword(type(model).forward)
    if keyword is not None:
        kwargs[keyword] = 1
    return model(**kwargs)


def _make_generator(device: torch.device, seed: int) -> torch.Generator:
    """Per-song RNG, on the compute device when that device supports one."""
    try:
        generator = torch.Generator(device=device)
    except (RuntimeError, TypeError):
        generator = torch.Generator()
    generator.manual_seed(int(seed))
    return generator


class HFGenerator:
    """Generate music codes for a batch of requests with paired CFG."""

    def __init__(self, model, tokenizer) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.device = next(model.parameters()).device

    def build_prompts(self, requests: Sequence[SongRequest]) -> list[list[int]]:
        return [r.prompt_ids(self.tokenizer) for r in requests]

    def close(self) -> None:
        from ..runtime import clear_device_cache

        self.model = None
        clear_device_cache(self.device)

    @torch.inference_mode()
    def generate(
        self,
        requests: Sequence[SongRequest],
        config: GenerationConfig | None = None,
        *,
        on_step: Callable[[int, int], None] | None = None,
    ) -> list[Generation]:
        """Generate one song per request, all in a single batch.

        ``on_step(step, active_songs)`` is called after every decoding step so a
        caller can draw a progress bar without this module importing one.
        """
        config = config or GenerationConfig()
        if self.model is None:
            raise RuntimeError("Generator is closed")
        requests = list(requests)
        if not requests:
            return []
        started = time.monotonic()

        prompts = self.build_prompts(requests)
        budgets = []
        for request, prompt in zip(requests, prompts, strict=True):
            remaining = config.context_tokens - max(len(prompt), len(UNCONDITIONAL_PROMPT_IDS))
            if remaining <= 0:
                raise ValueError(
                    f"request {request.id!r} needs {len(prompt)} prompt tokens, which "
                    f"leaves no room in the {config.context_tokens}-token context"
                )
            budgets.append(min(remaining, config.max_new_tokens or remaining))

        # Rows alternate conditional / unconditional so song i owns rows 2i, 2i+1.
        rows = [ids for prompt in prompts for ids in (prompt, UNCONDITIONAL_PROMPT_IDS)]
        input_ids, attention_mask, position_ids = self._left_pad(rows)
        prefix_width = input_ids.shape[-1]
        static_cache = config.cache_implementation == "static" or (
            config.cache_implementation == "auto" and self.device.type == "mps"
        )
        cache_arguments = {}
        if static_cache:
            from .cache import BucketedStaticCache

            # Grow KV buffers and the decode mask in blocks. Growing them
            # every token creates many MPS graph variants on long songs.
            capacity = prefix_width + max(budgets)
            cache_arguments["past_key_values"] = BucketedStaticCache(
                config=self.model.config, max_cache_len=capacity
            )
            visible_length = cache_arguments["past_key_values"].expose(prefix_width)
            cache_arguments["cache_position"] = torch.arange(prefix_width, device=self.device)
            fixed_mask = torch.zeros(
                (len(rows), capacity), dtype=attention_mask.dtype, device=self.device
            )
            fixed_mask[:, :prefix_width] = attention_mask
            attention_mask = fixed_mask[:, :visible_length]

        outputs = _forward(
            self.model,
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            use_cache=True,
            **cache_arguments,
        )
        cache = outputs.past_key_values
        logits = outputs.logits[:, -1, :]

        songs = len(requests)
        generators = [
            _make_generator(self.device, r.seed if r.seed is not None else config.seed + i)
            for i, r in enumerate(requests)
        ]
        histories: list[list[int]] = [[] for _ in range(songs)]
        done = [False] * songs
        next_position = position_ids[:, -1:] + 1

        for step in range(max(budgets)):
            candidates = gather_candidates(logits)
            guided = apply_cfg(candidates[0::2], candidates[1::2], config.cfg_scale)

            tokens: list[int] = []
            for index in range(songs):
                if done[index]:
                    tokens.append(MUSIC_PAD_ID)
                    continue
                row = guided[index : index + 1]
                generator = generators[index]
                if generator.device.type != row.device.type:
                    row = row.to(generator.device)
                choice = sample(
                    row,
                    temperature=config.temperature,
                    top_p=config.top_p,
                    top_k=config.top_k,
                    generator=generator,
                )
                token = int(candidate_to_token(int(choice.item())))
                histories[index].append(token)
                if token == MUSIC_EOS_ID or len(histories[index]) >= budgets[index]:
                    done[index] = True
                tokens.append(token)

            if on_step is not None:
                on_step(step + 1, sum(1 for flag in done if not flag))
            if all(done):
                break

            # The sampled token enters both branches of its pair.
            step_ids = torch.tensor(
                [t for token in tokens for t in (token, token)],
                dtype=torch.long,
                device=self.device,
            ).unsqueeze(1)
            step_arguments = {}
            if static_cache:
                slot = prefix_width + step
                step_arguments["cache_position"] = torch.tensor([slot], device=self.device)
                indices = step_arguments["cache_position"].expand(len(rows), 1)
                fixed_mask.scatter_(1, indices, 1)
                attention_mask = fixed_mask[:, :cache.expose(slot + 1)]
            else:
                attention_mask = torch.cat(
                    [attention_mask, torch.ones_like(attention_mask[:, :1])], dim=1
                )
            outputs = _forward(
                self.model,
                input_ids=step_ids,
                attention_mask=attention_mask,
                position_ids=next_position,
                past_key_values=cache,
                use_cache=True,
                **step_arguments,
            )
            cache = outputs.past_key_values
            logits = outputs.logits[:, -1, :]
            next_position = next_position + 1

        elapsed = time.monotonic() - started
        results = []
        for index, request in enumerate(requests):
            try:
                codes, ended = completion_to_codes(histories[index])
            except CompletionError as error:
                raise CompletionError(f"request {request.id!r}: {error}") from None
            results.append(
                Generation(
                    id=request.id,
                    codes=codes,
                    ended_on_eos=ended,
                    prompt_tokens=len(prompts[index]),
                    seed=int(generators[index].initial_seed()),
                    seconds=elapsed,
                    metadata={
                        "cfg_scale": config.cfg_scale,
                        "temperature": config.temperature,
                        "top_p": config.top_p,
                        "top_k": config.top_k,
                        "token_budget": budgets[index],
                        "backend": "transformers",
                        "stop_reason": "music_eos" if ended else "length",
                        "cache_implementation": "static" if static_cache else "dynamic",
                        "device": str(self.device),
                        "dtype": str(next(self.model.parameters()).dtype),
                    },
                    prompt_ids=prompts[index],
                    response_ids=histories[index],
                )
            )
        return results

    def _left_pad(self, rows: Sequence[Sequence[int]]):
        """Left-pad so every row's last token is real and decoding stays aligned."""
        width = max(len(row) for row in rows)
        input_ids = torch.full((len(rows), width), MUSIC_PAD_ID, dtype=torch.long)
        attention_mask = torch.zeros((len(rows), width), dtype=torch.long)
        for index, row in enumerate(rows):
            input_ids[index, width - len(row) :] = torch.tensor(row, dtype=torch.long)
            attention_mask[index, width - len(row) :] = 1
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)
        # RoPE positions must ignore the padding, so derive them from the mask.
        position_ids = (attention_mask.cumsum(dim=-1) - 1).clamp(min=0)
        return input_ids, attention_mask, position_ids
