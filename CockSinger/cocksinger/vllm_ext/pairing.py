"""The paired-request protocol, shared by the scheduler and the worker.

Every song is two engine requests -- a conditional branch and an unconditional
one -- that must be scheduled, stepped and retired together.  vLLM has no notion
of coupled requests, so the coupling is carried in ``SamplingParams.extra_args``
and re-derived from explicit identity at every point where it matters.  Nothing
here assumes the two branches ended up next to each other in the batch; the
engine is free to reorder rows, and it does.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from typing import Any

from ..constants import MUSIC_EOS_ID
from . import PAIR_KEY

SAFE_ID = re.compile(r"[A-Za-z0-9_.-]{1,160}")

#: Sampler options this decoding path does not implement.  Accepting them
#: silently would change the distribution in ways the guidance math assumes away.
UNSUPPORTED_FIELDS = (
    "logprobs",
    "prompt_logprobs",
    "allowed_token_ids",
    "logit_bias",
    "bad_words",
    "structured_outputs",
)

REQUIRED_VALUES = (
    ("n", 1),
    ("min_tokens", 0),
    ("ignore_eos", False),
    ("repetition_penalty", 1.0),
    ("presence_penalty", 0.0),
    ("frequency_penalty", 0.0),
    ("min_p", 0.0),
)


def require(condition: Any, message: str) -> None:
    if not condition:
        raise ValueError(f"paired CFG: {message}")


def pair_metadata(pair: str, role: str, scale: float, wave: str, wave_pairs: int) -> dict[str, Any]:
    """Build the ``extra_args`` payload for one branch."""
    return {
        PAIR_KEY: {
            "pair": pair,
            "role": role,
            "scale": float(scale),
            "wave": wave,
            "wave_pairs": int(wave_pairs),
        }
    }


def parse_pair(params) -> dict[str, Any]:
    """Read and fully validate one request's pairing metadata."""
    extra = getattr(params, "extra_args", None) or {}
    require(set(extra) == {PAIR_KEY}, "only explicit paired-CFG requests are supported")
    meta = extra[PAIR_KEY]
    require(
        isinstance(meta, dict)
        and set(meta) == {"pair", "role", "scale", "wave", "wave_pairs"},
        "malformed pairing metadata",
    )
    for key in ("pair", "wave"):
        require(isinstance(meta[key], str) and SAFE_ID.fullmatch(meta[key]), f"unsafe {key} id")
    require(meta["role"] in ("cond", "uncond"), f"unknown branch {meta['role']!r}")
    require(
        isinstance(meta["scale"], (int, float))
        and math.isfinite(meta["scale"])
        and 1 <= meta["scale"] <= 3,
        "cfg scale must be finite and in [1, 3]",
    )
    require(isinstance(meta["wave_pairs"], int) and 1 <= meta["wave_pairs"] <= 64, "invalid wave size")

    for field, value in REQUIRED_VALUES:
        require(getattr(params, field, None) == value, f"{field} must be {value} in paired inference")
    require(
        list(params.stop_token_ids or []) == [MUSIC_EOS_ID] and not params.stop,
        "only the music EOS may stop a branch",
    )
    require(isinstance(params.max_tokens, int) and params.max_tokens > 0, "a token cap is required")
    require(params.seed is not None, "an explicit per-song seed is required")
    for field in UNSUPPORTED_FIELDS:
        require(not getattr(params, field, None), f"{field} is not supported by this entrypoint")
    return meta


def pair_rows(requests: Sequence[Any]) -> list[tuple[int, int, float]]:
    """Group batch rows into ``(conditional, unconditional, scale)`` triples.

    Rows are matched by declared identity, never by adjacency, and both branches
    are checked to have identical sampling settings and identical histories --
    the histories are the real invariant, since one token is sampled per step
    and written into both.
    """
    groups: dict[tuple[str, str], dict[str, tuple[int, Any]]] = {}
    for index, request in enumerate(requests):
        meta = parse_pair(request.sampling_params)
        group = groups.setdefault((meta["wave"], meta["pair"]), {})
        require(meta["role"] not in group, f"duplicate {meta['role']} branch for {meta['pair']}")
        group[meta["role"]] = (index, request, meta)

    pairs: list[tuple[int, int, float]] = []
    for branches in groups.values():
        require(set(branches) == {"cond", "uncond"}, "an unpaired branch reached the model step")
        (cond_index, cond, cond_meta) = branches["cond"]
        (uncond_index, uncond, uncond_meta) = branches["uncond"]
        require(
            cond_meta["scale"] == uncond_meta["scale"]
            and cond_meta["wave_pairs"] == uncond_meta["wave_pairs"],
            "the two branches disagree on the pair configuration",
        )
        for field in ("max_tokens", "temperature", "top_p", "top_k", "seed"):
            require(
                getattr(cond.sampling_params, field) == getattr(uncond.sampling_params, field),
                f"the two branches disagree on {field}",
            )
        cond_history, uncond_history = cond.output_token_ids, uncond.output_token_ids
        require(
            len(cond_history) == len(uncond_history)
            and (not cond_history or cond_history[-1] == uncond_history[-1]),
            "conditional and unconditional histories diverged",
        )
        pairs.append((cond_index, uncond_index, float(cond_meta["scale"])))
    return pairs


def validate_capacity(
    requests: Sequence[Any],
    *,
    max_rows: int,
    max_prefill_tokens: int,
    block_size: int,
    available_blocks: int,
    context_tokens: int,
) -> list[tuple[int, int, float]]:
    """Refuse a wave that cannot run to completion without preemption.

    Pairs cannot survive a preemption -- evicting one branch's KV desynchronizes
    the guidance -- so the worst-case KV reservation for the whole wave has to fit
    before anything is admitted.  Failing here is recoverable: use fewer pairs.
    """
    pairs = pair_rows(requests)
    require(len(requests) <= max_rows, "wave exceeds the engine's row capacity")
    require(
        sum(len(r.prompt_token_ids) for r in requests) <= max_prefill_tokens,
        "the wave's combined prefill exceeds the token budget; reduce batch_pairs",
    )
    needed = 1  # vLLM reserves a null block.
    for request in requests:
        total = len(request.prompt_token_ids) + request.sampling_params.max_tokens
        require(total <= context_tokens, "a branch exceeds the total context limit")
        needed += math.ceil(total / block_size)
    require(
        needed <= available_blocks,
        f"the wave needs {needed} KV blocks but only {available_blocks} are free; "
        "reduce batch_pairs",
    )
    return pairs
