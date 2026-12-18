"""Prompt construction: the exact scaffold the checkpoint was trained on.

The model was supervised on a Qwen3 chat turn with thinking disabled, followed
immediately by the music BOS token.  Both the conditional and the unconditional
branch of classifier-free guidance must use this scaffold verbatim -- a single
extra newline shifts the whole distribution.

Layout of a conditional prompt::

    <|im_start|>user\\n
    Generate a complete song matching the following request.\\n
    \\n
    Detailed musical direction:\\n
    {tags}\\n
    \\n
    Lyrics and structure:\\n
    {lyrics}\\n
    \\n
    Music:\\n
    <|im_end|>\\n<|im_start|>assistant\\n<think>\\n\\n</think>\\n\\n
    <music_bos>

The unconditional branch is a fixed, much shorter turn that carries no style
and no lyrics; it is the "empty condition" the model saw during training.
"""

from __future__ import annotations

from collections.abc import Sequence

from .constants import (
    IM_END_ID,
    IM_START_ID,
    MUSIC_BOS_ID,
    THINK_CLOSE_ID,
    THINK_OPEN_ID,
)

# <|im_start|>user\n
USER_PREFIX_IDS: list[int] = [IM_START_ID, 872, 198]
# <|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n
ASSISTANT_PREFIX_IDS: list[int] = [
    IM_END_ID,
    198,
    IM_START_ID,
    77091,
    198,
    THINK_OPEN_ID,
    271,
    THINK_CLOSE_ID,
    271,
]

UNCONDITIONAL_QUERY = (
    "Generate a complete song matching the following conditions.\nMusic:\n"
)

# Pre-tokenized form of ``UNCONDITIONAL_QUERY``; kept as literals so the
# unconditional branch never depends on tokenizer files being present.
UNCONDITIONAL_QUERY_IDS: list[int] = [
    31115,
    264,
    4583,
    5492,
    12579,
    279,
    2701,
    4682,
    624,
    24128,
    510,
]

UNCONDITIONAL_PROMPT_IDS: list[int] = (
    USER_PREFIX_IDS + UNCONDITIONAL_QUERY_IDS + ASSISTANT_PREFIX_IDS + [MUSIC_BOS_ID]
)

INSTRUMENTAL_LYRICS = "Instrumental; no lyrics."


class PromptError(ValueError):
    """Raised when a request or a prompt violates the checkpoint contract."""


def build_query(tags: str | None, lyrics: str | None) -> str:
    """Render the user turn's text for one song request.

    ``tags`` is free-form style/production direction and may be omitted, which
    reproduces the lyrics-only training view.  Empty ``lyrics`` renders the
    instrumental phrasing the model saw for songs without sung words.
    """
    blocks = ["Generate a complete song matching the following request."]
    tags = (tags or "").strip()
    lyrics = (lyrics or "").strip()
    if tags:
        blocks.append(f"Detailed musical direction:\n{tags}")
    blocks.append(f"Lyrics and structure:\n{lyrics or INSTRUMENTAL_LYRICS}")
    blocks.append("Music:")
    return "\n\n".join(blocks) + "\n"


def build_prompt_ids(query_ids: Sequence[int]) -> list[int]:
    """Wrap tokenized user text in the chat scaffold and the music BOS."""
    query_ids = list(query_ids)
    if not query_ids:
        raise PromptError("the tokenized query must not be empty")
    if any(type(i) is not int or not 0 <= i < 151643 for i in query_ids):
        raise PromptError(
            "the query must tokenize to plain text IDs; special, music or section tokens "
            "are never part of a prompt"
        )
    return USER_PREFIX_IDS + query_ids + ASSISTANT_PREFIX_IDS + [MUSIC_BOS_ID]


def encode_query(tokenizer, query: str) -> list[int]:
    """Tokenize user text with special-token expansion disabled.

    Works with both ``transformers`` and raw ``tokenizers``. The flag disables
    automatic wrapping; literal control tokens must still be rejected by
    :func:`build_prompt_ids`.
    """
    if hasattr(tokenizer, "encode") and not hasattr(tokenizer, "get_vocab_size"):
        return list(tokenizer.encode(query, add_special_tokens=False))
    return list(tokenizer.encode(query, add_special_tokens=False).ids)


def build_prompt(tokenizer, tags: str | None, lyrics: str | None) -> list[int]:
    """Tokenize and wrap one request in a single call."""
    return build_prompt_ids(encode_query(tokenizer, build_query(tags, lyrics)))


def validate_prompt_ids(prompt_ids: Sequence[int], *, unconditional: bool = False) -> list[int]:
    """Re-derive the scaffold from a prompt and reject anything that differs."""
    prompt_ids = list(prompt_ids)
    if unconditional:
        if prompt_ids != UNCONDITIONAL_PROMPT_IDS:
            raise PromptError(
                "the unconditional branch must use the frozen empty-condition prompt"
            )
        return prompt_ids
    head, tail = len(USER_PREFIX_IDS), len(ASSISTANT_PREFIX_IDS) + 1
    if len(prompt_ids) <= head + tail:
        raise PromptError("prompt is too short to contain a query")
    if prompt_ids != build_prompt_ids(prompt_ids[head:-tail]):
        raise PromptError("prompt does not match the trained chat scaffold")
    return prompt_ids
